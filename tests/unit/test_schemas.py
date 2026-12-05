from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from ata.schemas import (
    EVIDENCE_STRENGTH,
    Claim,
    ClaimDraft,
    Evidence,
    EvidenceDraft,
    EvidenceKind,
    ExploreOutput,
    FailureAnalysis,
    Finding,
    GapDraft,
    GapOutput,
    GeneratedTests,
    MinimizedTest,
    RoleUsage,
    Strength,
    TargetRef,
    VerifierOutput,
    derive_strength,
)


def evidence(kind: EvidenceKind, *, grounded: bool = True) -> Evidence:
    return Evidence(
        kind=kind, file="pricing.py", line_start=3, line_end=4, quote="...", grounded=grounded
    )


@pytest.mark.parametrize(
    ("kinds", "expected"),
    [
        ([], "none"),
        (["name_only"], "weak"),
        (["caller"], "medium"),
        (["caller", "docstring"], "strong"),
        (["name_only", "caller"], "medium"),
        (["probe"], "none"),
        (["user_context"], "strong"),
    ],
)
def test_strength_is_the_strongest_grounded_evidence(
    kinds: list[EvidenceKind], expected: Strength
) -> None:
    assert derive_strength(evidence(kind) for kind in kinds) == expected


def test_ungrounded_evidence_counts_for_nothing() -> None:
    assert derive_strength([evidence("docstring", grounded=False)]) == "none"
    assert derive_strength([evidence("docstring", grounded=False), evidence("caller")]) == "medium"


def test_a_probe_never_supports_intended_behaviour() -> None:
    # A probe shows what the code does today, not what it should do.
    assert EVIDENCE_STRENGTH["probe"] == "none"


def test_a_claim_cannot_carry_a_strength_its_evidence_does_not_support() -> None:
    weak = (evidence("name_only"),)
    Claim(id="c1", kind="returns", statement="returns the total", evidence=weak, strength="weak")
    with pytest.raises(ValidationError, match="derived from grounded evidence"):
        Claim(
            id="c1", kind="returns", statement="returns the total", evidence=weak, strength="strong"
        )


def test_evidence_is_ungrounded_until_code_says_otherwise() -> None:
    item = Evidence(kind="docstring", file="a.py", line_start=1, line_end=1, quote="x")
    assert item.grounded is False


def test_stored_models_are_frozen_and_reject_unknown_fields() -> None:
    usage = RoleUsage(input_tokens=1)
    with pytest.raises(ValidationError, match="frozen"):
        usage.input_tokens = 2  # type: ignore[misc]
    with pytest.raises(ValidationError, match="extra"):
        RoleUsage(input_tokens=1, cached_tokens=5)  # type: ignore[call-arg]


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_confidence_stays_between_zero_and_one(confidence: float) -> None:
    with pytest.raises(ValidationError):
        Finding(
            signature="s",
            classification="real_bug",
            root_cause="r",
            evidence=(),
            confidence=confidence,
            test_ids=("t1",),
        )


def test_target_parses_functions_and_methods() -> None:
    function = TargetRef.parse("widgets.pricing:apply_discount")
    assert (function.module, function.qualname) == ("widgets.pricing", "apply_discount")
    method = TargetRef.parse("widgets.cart:Cart.total")
    assert method.qualname == "Cart.total"
    assert method.display == "widgets.cart:Cart.total"


@pytest.mark.parametrize("text", ["widgets.pricing", "widgets.pricing:", ":apply_discount", ""])
def test_target_rejects_anything_else(text: str) -> None:
    with pytest.raises(ValueError, match=r"pkg\.module:function"):
        TargetRef.parse(text)


# ------------------------------------------------------------------- model-facing


def walk(node: Any) -> list[dict[str, Any]]:
    """Every JSON-schema object node, at any depth."""
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        found.append(node)
        for value in node.values():
            found += walk(value)
    elif isinstance(node, list):
        for value in node:
            found += walk(value)
    return found


@pytest.mark.parametrize(
    "schema",
    [ExploreOutput, GeneratedTests, FailureAnalysis, VerifierOutput, MinimizedTest, GapOutput],
)
def test_model_facing_schemas_stay_within_what_every_provider_accepts(
    schema: type[BaseModel],
) -> None:
    """All fields required, no defaults, no value constraints, no open-ended objects."""
    for node in walk(schema.model_json_schema()):
        if node.get("type") == "object":
            properties = node.get("properties", {})
            assert isinstance(properties, dict)
            assert set(node.get("required", [])) == set(properties), "every field is required"
            assert node.get("additionalProperties") is False, "no free-form objects"
        banned = {"default", "minLength", "maxLength", "pattern", "format", "minimum", "maximum"}
        banned |= {"minItems", "maxItems", "exclusiveMinimum", "exclusiveMaximum"}
        assert not banned & set(node), f"{banned & set(node)} is not portable"


def test_a_model_cannot_set_trust_fields() -> None:
    for name in ("grounded", "strength", "confidence"):
        for schema in (
            EvidenceDraft,
            ClaimDraft,
            FailureAnalysis,
            VerifierOutput,
            MinimizedTest,
            GapDraft,
            GapOutput,
        ):
            assert name not in schema.model_fields
    with pytest.raises(ValidationError, match="extra"):
        EvidenceDraft.model_validate(
            {
                "kind": "docstring",
                "file": "a.py",
                "line_start": 1,
                "line_end": 1,
                "quote": "q",
                "grounded": True,
            }
        )


def test_a_model_cannot_propose_probe_evidence() -> None:
    with pytest.raises(ValidationError):
        EvidenceDraft.model_validate(
            {"kind": "probe", "file": None, "line_start": None, "line_end": None, "quote": "q"}
        )


@pytest.mark.parametrize("text", ["m:f()", "m:f; import os", "m-x:f", "1m:f", "m:f g", "m:.f"])
def test_target_accepts_only_dotted_identifiers(text: str) -> None:
    with pytest.raises(ValueError, match=r"pkg\.module:function"):
        TargetRef.parse(text)
