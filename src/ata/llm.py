"""One way to ask a model for a typed answer.

Every model step outside the two agents goes through ``call_structured``: render the
prompt, call the role's model with ``with_structured_output``, validate the answer,
re-ask once if it does not fit the schema, and report the tokens spent. Keeping this in
one place means retries, token accounting and the differences between providers are
handled once instead of in every node.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
from pydantic import BaseModel

from ata.models import ModelRegistry, model_tag
from ata.schemas import RoleUsage
from ata.settings import Role


class StructuredOutputError(RuntimeError):
    """The model did not return a usable answer, even after being asked again."""

    def __init__(self, message: str, usage: RoleUsage) -> None:
        super().__init__(message)
        self.usage = usage
        """Tokens spent on the failed attempts, so they still count against the budget."""


@dataclass(frozen=True)
class Structured[T: BaseModel]:
    value: T
    usage: RoleUsage


REASK = (
    "Your previous answer could not be used: {problem}\n\n"
    "Answer again with the complete result. Follow the required structure exactly and "
    "fill in every field."
)


async def call_structured[T: BaseModel](
    models: ModelRegistry, role: Role, schema: type[T], *, system: str, user: str
) -> Structured[T]:
    """Ask the role's model for an answer of type ``schema``.

    Raises:
        StructuredOutputError: the second answer was unusable as well.
    """
    return await call_structured_messages(
        models, role, schema, [SystemMessage(system), HumanMessage(user)]
    )


async def call_structured_messages[T: BaseModel](
    models: ModelRegistry,
    role: Role,
    schema: type[T],
    initial_messages: Sequence[BaseMessage],
) -> Structured[T]:
    """Ask the role's model for ``schema`` from an existing conversation history.

    The answer is requested with ``include_raw=True`` so the raw message is available
    too: that is where token usage lives, and it lets a malformed answer come back as a
    value to handle instead of an exception from inside the provider's parser.

    One re-ask is made when the answer does not validate. The re-ask is a new user
    message stating the problem; the failed answer itself is not replayed, because
    replaying a tool-call message has provider-specific rules.

    Raises:
        StructuredOutputError: the second answer was unusable as well.
    """
    model = models.get(role).with_structured_output(
        schema, include_raw=True, **models.structured_output_kwargs(role)
    )
    runnable = cast(Runnable[list[BaseMessage], dict[str, Any]], model)
    messages: list[BaseMessage] = list(initial_messages)
    usage = RoleUsage()
    problem = ""

    spec = models.spec(role)
    for attempt in (1, 2):
        # The role and model are attached to the call here as well as in the model
        # factory, so the whole step (model call and parsing) is attributed in a trace,
        # whichever way the model object was created.
        config: RunnableConfig = {
            "run_name": f"{role}:{schema.__name__}:attempt{attempt}",
            "tags": [f"role:{role}", model_tag(spec)],
            "metadata": {"ata_role": role, "ata_provider": spec.provider, "ata_model": spec.model},
        }
        try:
            answer = await runnable.ainvoke(messages, config=config)
        except Exception as exc:
            if attempt == 1 and is_output_parse_error(exc):
                problem = str(exc)[:1500]
                messages = [*messages, HumanMessage(REASK.format(problem=problem))]
                continue
            raise
        usage = usage + usage_of(answer.get("raw"))
        parsed = answer.get("parsed")
        if isinstance(parsed, schema):
            return Structured(parsed, usage)
        problem = _describe(answer.get("parsing_error"), parsed)
        if attempt == 1:
            messages = [*messages, HumanMessage(REASK.format(problem=problem))]

    raise StructuredOutputError(
        f"the {role} model did not return a valid {schema.__name__}: {problem}", usage
    )


def is_output_parse_error(exc: Exception) -> bool:
    """True when a provider rejected the model's generated JSON or tool call format."""
    if type(exc).__name__ != "BadRequestError":
        return False
    text = str(exc)
    return "output_parse_failed" in text or "json_validate_failed" in text


def usage_of(raw: Any) -> RoleUsage:
    """Token counts from a raw model message.

    A provider that reports none counts as zero tokens but still as one call, so
    missing usage is visible in the totals.
    """
    metadata = getattr(raw, "usage_metadata", None) or {}
    return RoleUsage(
        input_tokens=int(metadata.get("input_tokens", 0)),
        output_tokens=int(metadata.get("output_tokens", 0)),
        calls=1,
    )


def _describe(error: Any, parsed: Any) -> str:
    if error is not None:
        return str(error)[:1500]
    if parsed is None:
        return "no structured answer was returned"
    return f"expected a structured answer, got {type(parsed).__name__}"
