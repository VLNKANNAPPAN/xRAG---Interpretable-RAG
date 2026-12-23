"""Versioned evidence records for the verification slice.

AnswerV1 describes the supported verified path. QueryResponse is the deprecated
baseline used only for historical comparison and existing clients.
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
        if self.authority is not None and (
            not self.authority.strip()
            or not self.authority_provenance
            or not self.authority_provenance.strip()
        ):
            raise ValueError("Authority requires supplied provenance")
        if (self.effective_from or self.effective_to) and (
            not self.effective_date_provenance
            or not self.effective_date_provenance.strip()
        ):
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
    evidence: tuple[EvidenceSpan, ...] = ()
    requested_question_facet: Identifier
    calculation: dict[str, Any] | None = None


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
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class AssessedClaim(Record):
    claim: Claim
    verification: Verification
    raw_candidate: dict[str, Any] | None = None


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
    published_text: str | None = None
    warnings: tuple[str, ...] = ()

    @model_validator(mode="after")
    def publication_invariants(self):
        if any(c.verification.status != "supported" for c in self.published_claims):
            raise ValueError("Only supported claims may be published in v1")
        if any(not c.claim.evidence for c in self.published_claims):
            raise ValueError("Published claims require evidence spans")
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
        expected = (
            " ".join(
                f"{c.claim.text} [{i + 1}]" for i, c in enumerate(self.published_claims)
            )
            or None
        )
        if self.published_text != expected:
            raise ValueError(
                "Published text must contain exactly the published claims and citation markers"
            )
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


class SourceFilter(Record):
    document_id: Identifier | None = None
    version_id: Identifier | None = None
    jurisdiction: Identifier | None = None
    scope: Identifier | None = None
    as_of: date | None = None


class DocumentMetadata(Record):
    document_id: Identifier | None = None
    title: str | None = None
    effective_from: date | None = None
    effective_to: date | None = None
    jurisdiction: str | None = None
    scope: str | None = None
    supersedes_version_id: Identifier | None = None
    authority: str | None = None
    authority_provenance: str | None = None
    effective_date_provenance: str | None = None


class EvidenceCandidate(Record):
    source_id: Identifier
    quote: str = Field(min_length=1, max_length=12000)
    start: Nonnegative | None = None
    end: Nonnegative | None = None
    role: Literal["support", "operand", "qualifier"] = "support"


class Operand(Record):
    value: str = Field(min_length=1, max_length=40)
    unit: str = Field(max_length=40)
    evidence_index: Nonnegative


class Calculation(Record):
    operation: Literal["sum", "difference", "ratio", "percent", "product"]
    operands: tuple[Operand, ...] = Field(min_length=2, max_length=8)
    result: str = Field(min_length=1, max_length=40)
    unit: str = Field(max_length=40)


class DraftClaim(Record):
    text: str = Field(min_length=1, max_length=2000)
    facet: Identifier
    type: Literal["direct", "comparison", "derived"] = "direct"
    evidence: tuple[EvidenceCandidate, ...] = Field(min_length=1, max_length=8)
    calculation: Calculation | None = None


class Draft(Record):
    requested_facets: tuple[Identifier, ...] = Field(min_length=1, max_length=12)
    claims: tuple[DraftClaim, ...] = Field(max_length=12)
    unmet_facets: tuple[Identifier, ...] = ()

    @model_validator(mode="after")
    def facets_are_declared(self):
        if len(set(self.requested_facets)) != len(self.requested_facets):
            raise ValueError("Question facets must be unique")
        if any(c.facet not in self.requested_facets for c in self.claims):
            raise ValueError("Every claim must reference a requested facet")
        if any(f not in self.requested_facets for f in self.unmet_facets):
            raise ValueError("Unmet facets must reference requested facets")
        return self


class VerifiedQueryRequest(Record):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=10)
    retrieval_method: Literal["dense", "hybrid"] = "dense"
    filters: SourceFilter = Field(default_factory=SourceFilter)
    requested_facets: tuple[Identifier, ...] = Field(default=(), max_length=12)

    @model_validator(mode="after")
    def nonblank(self):
        if not self.query.strip():
            raise ValueError("Question cannot be blank")
        return self


class EvidenceSnapshot(Record):
    snapshot_id: Identifier
    corpus_revision: Nonnegative
    created_at: datetime
    sources: tuple[RetrievedChunk, ...]
    generation_source_ids: tuple[Identifier, ...]
    verification_source_ids: tuple[Identifier, ...]
    filters: SourceFilter
    retrieval_method: str
    embedding_fingerprint: str | None
    generation_settings: dict[str, Any]
    verifier_settings: dict[str, Any]

    @model_validator(mode="after")
    def source_identity(self):
        ids = [s.id for s in self.sources]
        if len(ids) != len(set(ids)):
            raise ValueError("Snapshot passage IDs must be unique")
        for context in (self.generation_source_ids, self.verification_source_ids):
            if len(context) != len(set(context)) or not set(context) <= set(ids):
                raise ValueError(
                    "Snapshot context IDs must identify its retained passages"
                )
        return self


class AnswerDetail(Record):
    answer: AnswerV1
    snapshot: EvidenceSnapshot

    @model_validator(mode="after")
    def exact_published_evidence(self):
        if self.answer.evidence_snapshot_id != self.snapshot.snapshot_id:
            raise ValueError("Answer and evidence snapshot identities differ")
        sources = {s.id: s for s in self.snapshot.sources}
        for assessed in (*self.answer.published_claims, *self.answer.withheld_claims):
            for span in (
                *assessed.claim.evidence,
                *assessed.verification.relevant_spans,
            ):
                source = sources.get(span.passage_id)
                if (
                    source is None
                    or source.text[span.start : span.end] != span.quote
                    or span.end > len(source.text)
                ):
                    raise ValueError(
                        "Assessed evidence must align exactly with the saved snapshot"
                    )
        return self


class ExplanationRequest(Record):
    mode: Literal["generator_sensitivity", "claim_support_attribution"] = (
        "generator_sensitivity"
    )
    groups: tuple[tuple[Identifier, ...], ...] = Field(min_length=1, max_length=4)
    claim_id: Identifier | None = None

    @model_validator(mode="after")
    def distinct_groups(self):
        ids = [key for group in self.groups for key in group]
        if any(not group for group in self.groups) or len(ids) != len(set(ids)):
            raise ValueError("Groups must be nonempty and disjoint")
        if self.mode == "claim_support_attribution" and not self.claim_id:
            raise ValueError("Support attribution requires an original claim ID")
        return self
