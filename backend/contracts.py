"""Versioned evidence records for the verification slice.

AnswerV1 is a target contract, not a claim that the baseline API implements
semantic verification or persistence. QueryResponse describes today's wire API.
"""

from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Identifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Digest = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{64}$")]
Nonnegative = Annotated[int, Field(ge=0)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class DocumentVersion(Record):
    document_id: Identifier
    version_id: Identifier
    content_digest: Digest
    filename: Identifier
    title: str | None = None
    extraction_version: Identifier
    imported_at: datetime
    effective_from: date | None = None
    effective_to: date | None = None
    jurisdiction: str | None = None
    scope: str | None = None
    supersedes_version_id: Identifier | None = None
    authority: str | None = None
    authority_provenance: str | None = None
    effective_date_provenance: str | None = None

    @model_validator(mode="after")
    def metadata_provenance(self):
        if self.authority is not None and not self.authority_provenance:
            raise ValueError("Authority requires supplied provenance")
        if (
            self.effective_from or self.effective_to
        ) and not self.effective_date_provenance:
            raise ValueError("Effective dates require supplied provenance")
        if (
            self.effective_from
            and self.effective_to
            and self.effective_from > self.effective_to
        ):
            raise ValueError("Effective date interval is reversed")
        if self.imported_at.utcoffset() is None:
            raise ValueError("Import time must include a timezone")
        return self


class Passage(Record):
    passage_id: Identifier
    document_id: Identifier
    version_id: Identifier
    page: Annotated[int, Field(ge=1)]
    section: str | None = None
    start: Nonnegative
    end: Nonnegative
    token_count: Nonnegative
    text: str = Field(min_length=1)
    text_digest: Digest
    tokenizer_version: Identifier
    embedding_version: Identifier

    @model_validator(mode="after")
    def character_interval(self):
        if self.end - self.start != len(self.text):
            raise ValueError("Passage offsets must cover its retained text")
        return self


class EvidenceSpan(Record):
    # Offsets are Python character indices into Passage.text, end-exclusive.
    passage_id: Identifier
    start: Nonnegative
    end: Nonnegative
    quote: str = Field(min_length=1)
    role: Literal["support", "contradiction", "operand", "qualifier"]

    @model_validator(mode="after")
    def character_interval(self):
        if self.end - self.start != len(self.quote):
            raise ValueError("Span offsets must cover its exact quote")
        return self

    def validate_against(self, passage: Passage):
        if (
            self.passage_id != passage.passage_id
            or passage.text[self.start : self.end] != self.quote
        ):
            raise ValueError("Evidence does not align with the retained passage")
        return self


class Claim(Record):
    claim_id: Identifier
    text: str = Field(min_length=1)
    type: Literal["direct", "comparison", "derived"]
    evidence: tuple[EvidenceSpan, ...] = Field(min_length=1)
    requested_question_facet: Identifier


class Verification(Record):
    status: Literal[
        "supported", "contradicted", "insufficient_evidence", "verification_unavailable"
    ]
    reason: str = Field(min_length=1)
    relevant_spans: tuple[EvidenceSpan, ...] = ()
    deterministic_checks: dict[str, Any] = Field(default_factory=dict)
    verifier_id: Identifier
    verifier_version: Identifier
    raw_diagnostic_scores: dict[str, float] = Field(default_factory=dict)


class AssessedClaim(Record):
    claim: Claim
    verification: Verification


class AnswerV1(Record):
    api_version: Literal["1.0"] = "1.0"
    answer_id: Identifier
    original_question: str = Field(min_length=1)
    evidence_snapshot_id: Identifier
    published_claims: tuple[AssessedClaim, ...] = ()
    withheld_claims: tuple[AssessedClaim, ...] = ()
    status: Literal["answered", "partial", "abstained", "failed"]
    unmet_facets: tuple[Identifier, ...] = ()
    usage: dict[str, Nonnegative] = Field(default_factory=dict)
    stage_timings_ms: dict[str, Annotated[float, Field(ge=0)]] = Field(
        default_factory=dict
    )
    failure_reason: str | None = None

    @model_validator(mode="after")
    def publication_invariants(self):
        if any(c.verification.status != "supported" for c in self.published_claims):
            raise ValueError("Only supported claims may be published in v1")
        if any(c.verification.status == "supported" for c in self.withheld_claims):
            raise ValueError(
                "Withheld diagnostics must describe unsupported or unavailable claims"
            )
        ids = [c.claim.claim_id for c in self.published_claims + self.withheld_claims]
        if len(ids) != len(set(ids)):
            raise ValueError("Claim IDs must be unique within an answer")
        if self.status in ("answered", "partial") and not self.published_claims:
            raise ValueError("Answered/partial responses require published claims")
        if self.status in ("abstained", "failed") and self.published_claims:
            raise ValueError("Abstained/failed responses cannot publish claims")
        if self.status == "partial" and not self.unmet_facets:
            raise ValueError("Partial responses must identify unmet facets")
        if self.status == "answered" and self.unmet_facets:
            raise ValueError("Answered responses cannot have unmet facets")
        if self.status == "failed" and not self.failure_reason:
            raise ValueError("Infrastructure failures require an explicit reason")
        if self.status != "failed" and self.failure_reason is not None:
            raise ValueError("Failure reasons belong to failed responses")
        return self


class RetrievedChunk(Record):
    id: Identifier
    doc_id: Identifier
    text: str
    metadata: dict[str, Any]
    source: str
    similarity: float


class Citation(Record):
    source_id: Identifier
    source: str
    page: int | None
    quote: str
    text: str | None = None


class QueryResponse(Record):
    """Compatible baseline response. No semantic support verdict is implied."""

    api_version: Literal["0.3"]
    evidence_validation: Literal["not_performed", "legacy_quote_and_number_checks"]
    answer: str | None
    refused: bool
    refusal_reasons: list[str]
    top_chunks: list[RetrievedChunk]
    source_documents: list[str]
    citations: list[Citation]
    warnings: list[str]
    generation_mode: Literal["groq", "extractive"]
    usage: dict[str, Nonnegative]
    metrics: dict[str, Annotated[float, Field(ge=0)]]
    attribution_method: str
    source_ablation: list[dict[str, Any]] | None = None
    explanation: dict[str, Any] | None = None
    explanation_error: str | None = None
