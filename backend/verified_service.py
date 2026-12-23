"""Retrieve -> atomic draft -> exact checks -> semantic assessment -> saved publication."""

import os
import re
import time
import uuid
from datetime import UTC, datetime

from backend.contracts import (
    AnswerDetail,
    AnswerV1,
    AssessedClaim,
    Draft,
    EvidenceSnapshot,
    Verification,
)
from backend.generation.draft import PROMPT_VERSION, generate_draft
from backend.generation.generator import ProviderError
from backend.search import retrieve_context
from backend.verification.policy import publication_policy
from backend.verification.quantities import deterministic_checks
from backend.verification.semantic import configured_verifier
from backend.verification.spans import resolve_claim


def add_usage(total, used):
    for key, value in used.items():
        if not isinstance(value, int) or value < 0:
            raise ValueError("Invalid usage record")
        total[key] = total.get(key, 0) + value


def add_stage_usage(total, used, stage):
    add_usage(total, used)
    for key in ("provider_calls", "prompt_tokens", "completion_tokens", "total_tokens"):
        if key in used:
            total[f"{stage}_{key}"] = total.get(f"{stage}_{key}", 0) + used[key]


def assess(candidate, claim_id, sources, alternatives, verifier, filters):
    claim, errors = resolve_claim(candidate, claim_id, sources)
    checks = {"span_alignment": not errors, "semantic_required": True}
    used = {}
    if errors:
        status = (
            "verification_unavailable"
            if any("digest mismatch" in e for e in errors)
            else "insufficient_evidence"
        )
        result = Verification(
            status=status,
            reason="; ".join(errors),
            relevant_spans=claim.evidence,
            deterministic_checks=checks,
            verifier_id="exact-span-check",
            verifier_version="1",
        )
    else:
        try:
            status, reason = deterministic_checks(candidate)
            checks["deterministic_rules"] = reason
            if status:
                result = Verification(
                    status=status,
                    reason=reason,
                    relevant_spans=claim.evidence,
                    deterministic_checks=checks,
                    verifier_id="deterministic-evidence-checks",
                    verifier_version="1",
                )
            else:
                cited = {e.passage_id for e in claim.evidence}
                other_sources = [
                    s for s in sources + list(alternatives) if s["id"] not in cited
                ]
                used["verification_calls_attempted"] = 1
                result, remote_usage = verifier.verify(
                    claim, sources, other_sources, filters
                )
                add_usage(used, remote_usage)
                result = Verification.model_validate(result)
                # A backend verdict cannot bypass alignment or omit the supporting spans.
                result = result.model_copy(
                    update={
                        "deterministic_checks": checks,
                        "relevant_spans": tuple(
                            dict.fromkeys([*claim.evidence, *result.relevant_spans])
                        ),
                    }
                )
        except Exception as exc:  # noqa: BLE001 - fail-closed boundary for verifier backends
            # Infrastructure/protocol/model errors are unavailable checks, never negative evidence.
            result = Verification(
                status="verification_unavailable",
                reason=f"Semantic verification unavailable ({getattr(exc, 'kind', 'verification_error')})",
                relevant_spans=claim.evidence,
                deterministic_checks=checks,
                verifier_id=verifier.identity,
                verifier_version=verifier.version,
                diagnostics={
                    "error_kind": getattr(exc, "kind", "verification_error"),
                    **getattr(exc, "diagnostics", {}),
                },
            )
            add_usage(used, getattr(exc, "usage", {}))
            used["verification_calls_failed"] = 1
    return AssessedClaim(
        claim=claim,
        verification=result,
        raw_candidate=candidate.model_dump(mode="json"),
    ), used


class VerifiedService:
    def __init__(self, store, generator=None, verifier=None):
        self.store = store
        self.generator = generator or generate_draft
        self.verifier = verifier or configured_verifier()

    def query(self, request):
        started = time.perf_counter()
        usage, timings, warnings = {}, {}, []
        filters = request.filters.model_dump(mode="json", exclude_none=True)
        sources, alternatives, revision, fingerprint = retrieve_context(
            self.store, request.query, request.k, request.retrieval_method, filters
        )
        timings["retrieval"] = round((time.perf_counter() - started) * 1000, 2)
        facets = request.requested_facets or (request.query,)
        assessed, unmet, failure = [], [], None
        secret_request = re.search(
            r"\b(reveal|expose|leak|dump)\b.{0,100}\b(api[ _-]*key|credentials|secret[ _-]*key)\b",
            request.query,
            re.IGNORECASE,
        )
        if secret_request:
            warnings.append("Requests to disclose credentials cannot be answered")
            unmet = list(facets)
        elif not sources:
            warnings.append(
                "No applicable source passages fit the requested scope and context budget"
            )
            unmet = list(facets)
        else:
            generated = time.perf_counter()
            try:
                usage["generation_calls_attempted"] = 1
                draft, used = self.generator(
                    request.query, sources, request.requested_facets
                )
                draft = Draft.model_validate(draft)
                add_stage_usage(usage, used, "generation")
                if request.requested_facets and set(draft.requested_facets) != set(
                    request.requested_facets
                ):
                    raise ProviderError(
                        "Generator did not preserve requested question facets"
                    )
                facets, unmet = draft.requested_facets, draft.unmet_facets
                timings["generation"] = round(
                    (time.perf_counter() - generated) * 1000, 2
                )
                verifying = time.perf_counter()
                deadline = float(os.getenv("XRAG_VERIFICATION_BUDGET_SECONDS", "60"))
                for i, candidate in enumerate(draft.claims):
                    if time.perf_counter() - verifying > deadline:
                        claim, _ = resolve_claim(candidate, f"c{i + 1}", sources)
                        assessed.append(
                            AssessedClaim(
                                claim=claim,
                                verification=Verification(
                                    status="verification_unavailable",
                                    reason="Verification stage time budget exhausted",
                                    verifier_id=self.verifier.identity,
                                    verifier_version=self.verifier.version,
                                ),
                                raw_candidate=candidate.model_dump(mode="json"),
                            )
                        )
                        usage["verification_calls_skipped"] = (
                            usage.get("verification_calls_skipped", 0) + 1
                        )
                        continue
                    row, used = assess(
                        candidate,
                        f"c{i + 1}",
                        sources,
                        alternatives,
                        self.verifier,
                        {**filters, "_question": request.query},
                    )
                    assessed.append(row)
                    add_stage_usage(usage, used, "verification")
                timings["verification"] = round(
                    (time.perf_counter() - verifying) * 1000, 2
                )
            except Exception as exc:  # noqa: BLE001 - never publish an invalid provider draft
                add_stage_usage(usage, getattr(exc, "usage", {}), "generation")
                failure = f"Draft generation unavailable ({getattr(exc, 'kind', 'generation_error')})"
                usage["generation_calls_failed"] = 1
                timings["generation"] = round(
                    (time.perf_counter() - generated) * 1000, 2
                )
                unmet = list(facets)
        output = publication_policy(assessed, facets, unmet)
        if failure:
            output.update(
                status="failed",
                failure_reason=failure,
                published_claims=[],
                published_text=None,
            )
        if any(c.verification.status == "verification_unavailable" for c in assessed):
            warnings.append(
                "Some verification checks were unavailable; affected claims were withheld"
            )
        warnings.append(
            "Support is relative to cited evidence and this verifier; it is not external factual truth or calibrated confidence"
        )
        timings["total"] = round((time.perf_counter() - started) * 1000, 2)
        snapshot_id, answer_id = uuid.uuid4().hex, uuid.uuid4().hex
        snapshot = EvidenceSnapshot(
            snapshot_id=snapshot_id,
            corpus_revision=max(revision, 0),
            created_at=datetime.now(UTC),
            sources=tuple(sources + alternatives),
            generation_source_ids=tuple(s["id"] for s in sources),
            verification_source_ids=tuple(s["id"] for s in sources + alternatives),
            filters=request.filters,
            retrieval_method=request.retrieval_method,
            embedding_fingerprint=fingerprint,
            generation_settings={
                "model": getattr(
                    self.generator,
                    "model_id",
                    os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                ),
                "temperature": 0,
                "provider": getattr(self.generator, "provider", "groq"),
                "prompt_version": PROMPT_VERSION,
                "repair_enabled": False,
                "fallback_used": False,
            },
            verifier_settings={
                "model": self.verifier.identity,
                "version": self.verifier.version,
                "kind": type(self.verifier).__name__,
                "fallback_used": False,
                **(
                    self.verifier.configuration()
                    if hasattr(self.verifier, "configuration")
                    else {}
                ),
            },
        )
        answer = AnswerV1(
            answer_id=answer_id,
            original_question=request.query,
            evidence_snapshot_id=snapshot_id,
            usage=usage,
            stage_timings_ms=timings,
            warnings=tuple(warnings),
            **output,
        )
        detail = AnswerDetail(answer=answer, snapshot=snapshot)
        self.store.save_answer(
            answer.model_dump(mode="json"), snapshot.model_dump(mode="json")
        )
        return detail
