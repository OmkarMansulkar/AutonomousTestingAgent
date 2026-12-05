import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from ata.llm import StructuredOutputError, call_structured
from ata.models import ModelRegistry
from ata.schemas import RoleUsage
from ata.settings import Settings
from tests.fakes import ScriptedChatModel, tool_call


class Verdict(BaseModel):
    """A verdict."""

    label: str
    score: int


def registry(settings: Settings, model: ScriptedChatModel) -> ModelRegistry:
    return ModelRegistry.from_models(settings.models, {"verifier": model})


async def ask(settings: Settings, model: ScriptedChatModel) -> tuple[Verdict, RoleUsage]:
    answer = await call_structured(
        registry(settings, model), "verifier", Verdict, system="Judge.", user="Is it a bug?"
    )
    return answer.value, answer.usage


async def test_a_valid_answer_is_returned_with_its_token_usage(settings: Settings) -> None:
    model = ScriptedChatModel(
        script=[Verdict(label="bug", score=3)], input_tokens=50, output_tokens=7
    )
    value, usage = await ask(settings, model)

    assert value == Verdict(label="bug", score=3)
    assert usage == RoleUsage(input_tokens=50, output_tokens=7, calls=1)
    assert model.calls[0].messages == [SystemMessage("Judge."), HumanMessage("Is it a bug?")]


async def test_an_invalid_answer_is_asked_again_once_with_the_problem_stated(
    settings: Settings,
) -> None:
    model = ScriptedChatModel(
        script=[tool_call("Verdict", label="bug"), Verdict(label="bug", score=3)],
        input_tokens=50,
        output_tokens=7,
    )
    value, usage = await ask(settings, model)

    assert value.score == 3
    assert usage == RoleUsage(input_tokens=100, output_tokens=14, calls=2), "both attempts count"
    second = model.calls[1].messages
    assert second[:2] == [SystemMessage("Judge."), HumanMessage("Is it a bug?")]
    assert "could not be used" in str(second[2].content) and "score" in str(second[2].content)
    assert len(second) == 3, "the failed answer itself is not replayed"


async def test_two_invalid_answers_raise_and_still_report_the_tokens(settings: Settings) -> None:
    model = ScriptedChatModel(
        script=[tool_call("Verdict", label="x"), AIMessage(content="no idea")]
    )
    with pytest.raises(
        StructuredOutputError, match="verifier model did not return a valid Verdict"
    ) as error:
        await ask(settings, model)
    assert error.value.usage.calls == 2
    assert error.value.usage.total_tokens == 240
    assert model.remaining == 0, "exactly one re-ask, never a third call"


async def test_a_text_answer_with_no_structure_is_asked_again(settings: Settings) -> None:
    model = ScriptedChatModel(script=["I think it is a bug.", Verdict(label="bug", score=1)])
    value, usage = await ask(settings, model)
    assert value.label == "bug" and usage.calls == 2
    assert "no structured answer" in str(model.calls[1].messages[2].content)


async def test_a_provider_that_reports_no_usage_counts_zero_tokens_but_one_call(
    settings: Settings,
) -> None:
    silent = AIMessage(
        content="",
        tool_calls=[{"name": "Verdict", "args": {"label": "ok", "score": 1}, "id": "1"}],
        usage_metadata={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    )
    _, usage = await ask(settings, ScriptedChatModel(script=[silent]))
    assert usage == RoleUsage(input_tokens=0, output_tokens=0, calls=1)


async def test_a_provider_error_is_not_swallowed(settings: Settings) -> None:
    model = ScriptedChatModel(script=[ConnectionError("provider down")])
    with pytest.raises(ConnectionError):
        await ask(settings, model)


async def test_a_provider_output_parse_bad_request_is_reasked_once(settings: Settings) -> None:
    class BadRequestError(RuntimeError):
        pass

    model = ScriptedChatModel(
        script=[
            BadRequestError("Error code: 400 - {'code': 'json_validate_failed'}"),
            Verdict(label="bug", score=2),
        ]
    )
    value, usage = await ask(settings, model)
    assert value == Verdict(label="bug", score=2)
    assert usage.calls == 1
    assert len(model.calls) == 2
    assert "json_validate_failed" in str(model.calls[1].messages[-1].content)


async def test_non_parse_bad_request_is_not_swallowed(settings: Settings) -> None:
    class BadRequestError(RuntimeError):
        pass

    model = ScriptedChatModel(script=[BadRequestError("invalid model id")])
    with pytest.raises(BadRequestError):
        await ask(settings, model)


async def test_the_configured_structured_output_method_is_passed_on(settings: Settings) -> None:
    models = settings.models.model_copy(
        update={
            "default": settings.models.default.model_copy(
                update={"structured_output_method": "function_calling"}
            )
        }
    )
    model = ScriptedChatModel(script=[Verdict(label="bug", score=3)])
    answer = await call_structured(
        ModelRegistry.from_models(models, {"verifier": model}),
        "verifier",
        Verdict,
        system="s",
        user="u",
    )
    assert answer.value.label == "bug"
