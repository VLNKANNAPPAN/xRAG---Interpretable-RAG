"""Bounded, persisted single-process experiments over an answer's original snapshot."""

import json
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import product

from backend.contracts import AnswerDetail, Draft, DraftClaim
from backend.explainability.coalitions import explain_game, semantic_retention
from backend.generation.draft import PROMPT_VERSION, generate_draft
from backend.verification.policy import publication_policy
from backend.verification.semantic import LLMVerifier, NLIVerifier, configured_verifier
from backend.verified_service import add_usage, assess


class ExperimentError(RuntimeError):
    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def validate_experiment(detail, request):
    if detail.answer.status not in ("answered", "partial"):
        raise ValueError("Explain an answered or partial saved answer")
    allowed = set(
        detail.snapshot.generation_source_ids
        if request.mode == "generator_sensitivity"
        else detail.snapshot.verification_source_ids
    )
    if any(key not in allowed for group in request.groups for key in group):
        raise ValueError(
            "Every selected passage must belong to the original experiment context"
        )
    if request.mode == "claim_support_attribution" and not any(
        c.claim.claim_id == request.claim_id
        for c in (*detail.answer.published_claims, *detail.answer.withheld_claims)
    ):
        raise ValueError("Claim ID does not belong to this answer")
    if request.mode == "claim_support_attribution":
        original = next(
            c
            for c in (*detail.answer.published_claims, *detail.answer.withheld_claims)
            if c.claim.claim_id == request.claim_id
        )
        if original.verification.status == "verification_unavailable":
            raise ValueError(
                "Support attribution requires a completed original verification verdict"
            )


def run_experiment(detail, request, generator, verifier, stopped=None, progress=None):
    validate_experiment(detail, request)
    started = time.perf_counter()
    snapshot, answer = detail.snapshot, detail.answer
    sources = [s.model_dump(mode="json") for s in snapshot.sources]
    allowed = list(
        snapshot.generation_source_ids
        if request.mode == "generator_sensitivity"
        else snapshot.verification_source_ids
    )
    selected = {key for group in request.groups for key in group}
    fixed = [key for key in allowed if key not in selected]
    masks = list(product((0, 1), repeat=len(request.groups)))
    full = (1,) * len(request.groups)
    usage, rows, calls = {}, {}, {"generation": 0, "verification": 0}
    original = next(
        (
            c
            for c in (*answer.published_claims, *answer.withheld_claims)
            if c.claim.claim_id == request.claim_id
        ),
        None,
    )
    reference = " ".join(c.claim.text for c in answer.published_claims)

    def persist_progress(in_flight=None):
        if progress:
            progress(
                {
                    "usage": dict(usage),
                    "calls": dict(calls),
                    "completed_coalitions": list(rows.values()),
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                    "in_flight": in_flight,
                    "valid_attribution": False,
                }
            )

    def check_budget():
        if stopped and stopped.is_set():
            raise ExperimentError("Worker interrupted; experiment is incomplete")
        if time.perf_counter() - started > 180 or sum(calls.values()) >= 100:
            raise ExperimentError("Experiment call/time budget exhausted")

    try:
        for mask in masks:
            check_budget()
            present = set(fixed) | {
                key for bit, group in zip(mask, request.groups) if bit for key in group
            }
            context = [s for s in sources if s["id"] in present]
            if mask == full:
                row = {
                    "outcome": "original_answer_reused",
                    "answer": reference
                    if request.mode == "generator_sensitivity"
                    else original.claim.text,
                    "score": 1.0
                    if request.mode == "generator_sensitivity"
                    or original.verification.status == "supported"
                    else 0.0,
                    "status": answer.status,
                    "exact_claim_retention": 1.0,
                }
            elif not context:
                row = {
                    "outcome": "empty_context_refusal",
                    "answer": None,
                    "score": 0.0,
                    "status": "abstained",
                    "exact_claim_retention": 0.0,
                }
            elif request.mode == "generator_sensitivity":
                calls["generation"] += 1
                persist_progress("generation")
                facets = tuple(
                    dict.fromkeys(
                        [
                            c.claim.requested_question_facet
                            for c in (*answer.published_claims, *answer.withheld_claims)
                        ]
                        + list(answer.unmet_facets)
                    )
                ) or (answer.original_question,)
                if generator is generate_draft:
                    draft, used = generator(
                        answer.original_question,
                        context,
                        facets,
                        model=snapshot.generation_settings["model"],
                    )
                else:
                    draft, used = generator(answer.original_question, context, facets)
                draft = Draft.model_validate(draft)
                add_usage(usage, used)
                if set(draft.requested_facets) != set(facets):
                    raise ExperimentError(
                        "Coalition generation changed the question facets"
                    )
                original_generation = set(snapshot.generation_source_ids)
                alternatives = [
                    s for s in sources if s["id"] not in original_generation
                ]
                assessed = []
                for i, candidate in enumerate(draft.claims):
                    check_budget()
                    calls["verification"] += 1
                    persist_progress("verification")
                    item, used = assess(
                        candidate,
                        f"coalition-c{i + 1}",
                        context,
                        alternatives,
                        verifier,
                        {
                            **snapshot.filters.model_dump(
                                mode="json", exclude_none=True
                            ),
                            "_question": answer.original_question,
                        },
                    )
                    add_usage(usage, used)
                    if item.verification.status == "verification_unavailable":
                        raise ExperimentError("A coalition verification call failed")
                    assessed.append(item)
                published = publication_policy(assessed, facets, draft.unmet_facets)
                text = " ".join(c.claim.text for c in published["published_claims"])
                retained = {c.claim.text for c in published["published_claims"]}
                row = {
                    "outcome": published["status"],
                    "status": published["status"],
                    "answer": text or None,
                    "score": 0.0,
                    "exact_claim_retention": sum(
                        c.claim.text in retained for c in answer.published_claims
                    )
                    / len(answer.published_claims),
                    "contradicted_claim_count": sum(
                        c.verification.status == "contradicted" for c in assessed
                    ),
                    "claims": [c.model_dump(mode="json") for c in assessed],
                }
            else:
                if original.raw_candidate is None:
                    raise ExperimentError(
                        "Original fixed claim lacks its candidate record"
                    )
                candidate = DraftClaim.model_validate(original.raw_candidate)
                kept = tuple(e for e in candidate.evidence if e.source_id in present)
                if (
                    not kept
                    or candidate.type == "derived"
                    and len(kept) != len(candidate.evidence)
                ):
                    row = {
                        "outcome": "insufficient_evidence",
                        "answer": original.claim.text,
                        "score": 0.0,
                    }
                else:
                    candidate = candidate.model_copy(update={"evidence": kept})
                    calls["verification"] += 1
                    persist_progress("verification")
                    item, used = assess(
                        candidate,
                        original.claim.claim_id,
                        context,
                        [],
                        verifier,
                        {
                            **snapshot.filters.model_dump(
                                mode="json", exclude_none=True
                            ),
                            "_question": answer.original_question,
                        },
                    )
                    add_usage(usage, used)
                    if item.verification.status == "verification_unavailable":
                        raise ExperimentError("A fixed-claim verification call failed")
                    row = {
                        "outcome": item.verification.status,
                        "answer": original.claim.text,
                        "score": float(item.verification.status == "supported"),
                        "verification": item.verification.model_dump(mode="json"),
                    }
            rows[mask] = {
                "mask": list(mask),
                "source_ids": [s["id"] for s in context],
                **row,
            }
            persist_progress()
        if request.mode == "generator_sensitivity":
            measured = [mask for mask in masks if mask != full and rows[mask]["answer"]]
            if measured and generator is generate_draft:
                from backend.embeddings.embedder import embedding_fingerprint

                if embedding_fingerprint() != snapshot.embedding_fingerprint:
                    raise ExperimentError(
                        "Original scoring embedder configuration is unavailable"
                    )
            scores = semantic_retention(
                reference, [rows[mask]["answer"] for mask in measured]
            )
            if len(scores) != len(measured):
                raise ExperimentError(
                    "Semantic scorer returned the wrong number of scores"
                )
            for mask, score in zip(measured, scores):
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise ExperimentError(
                        "Semantic scorer returned an invalid retention score"
                    )
                rows[mask]["score"] = score
        explained = explain_game(
            {mask: rows[mask]["score"] for mask in masks},
            [f"group-{i + 1}" for i in range(len(request.groups))],
            "shap",
        )
    except Exception as exc:
        add_usage(usage, getattr(exc, "usage", {}))
        diagnostics = {
            "usage": usage,
            "calls": calls,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            "completed_coalitions": list(rows.values()),
            "valid_attribution": False,
        }
        message = (
            str(exc)
            if isinstance(exc, ExperimentError)
            else "Coalition execution failed; no attribution was published"
        )
        raise ExperimentError(message, diagnostics) from exc
    by_id = {s["id"]: s for s in sources}
    return {
        "method": "shap",
        "mode": request.mode,
        "answer_id": answer.answer_id,
        "snapshot_id": snapshot.snapshot_id,
        "claim_id": request.claim_id,
        "conditional": bool(fixed),
        "fixed_source_ids": fixed,
        "fixed_verification_source_ids": [
            key
            for key in snapshot.verification_source_ids
            if key not in snapshot.generation_source_ids
        ]
        if request.mode == "generator_sensitivity"
        else [],
        "groups": [list(g) for g in request.groups],
        "score_definition": "max(0, cosine(original published answer, coalition published answer)); refusal=0"
        if request.mode == "generator_sensitivity"
        else "Indicator that the original fixed claim receives a supported verdict from the same verification pipeline",
        "empty_context_policy": "Application refusal=0 when no passages remain; fixed-only context is evaluated when conditional",
        "full_answer_reused": True,
        "generation_settings": snapshot.generation_settings,
        "verifier_settings": snapshot.verifier_settings,
        "coalition_count": len(rows),
        "additional_generation_calls": calls["generation"],
        "verification_calls_attempted": calls["verification"],
        "usage": usage,
        "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        "coalitions": [rows[mask] for mask in masks],
        "sources": [
            {
                "source_id": f"group-{i + 1}",
                "source": ", ".join(
                    dict.fromkeys(by_id[key]["source"] for key in group)
                ),
                "page": None,
                "text": "\n\n".join(by_id[key]["text"] for key in group),
                "shap_value": explained["shap"]["values"][i],
            }
            for i, group in enumerate(request.groups)
        ],
        "limitations": [
            "Attribution explains a measured source intervention, not hidden reasoning or factual correctness.",
            "Cosine similarity can miss negation, quantities and swapped entities; inspect coalition claims and verdicts.",
            "Provider outputs can vary at temperature zero. One run is not an estimate of expected provider behavior; repeat representative runs three times.",
            "Excluded feature passages remain fixed in conditional experiments. Retrieval is never rerun.",
            "Failed coalition calls invalidate the entire attribution; they are not zero contributions.",
        ],
        **explained,
    }


class JobManager:
    def __init__(self, store, generator=None, verifier=None):
        self.store, self.generator, self.verifier = (
            store,
            generator or generate_draft,
            verifier,
        )
        self.lock, self.stopped = threading.Lock(), threading.Event()
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="xrag-explanation"
        )
        with store.connect() as db:
            db.execute(
                "UPDATE explanation_jobs SET state='incomplete',error='Worker interrupted before completion' WHERE state IN ('queued','running')"
            )

    def submit(self, answer_id, request):
        saved = self.store.answer(answer_id)
        if saved is None:
            raise KeyError("Saved answer not found")
        detail = AnswerDetail.model_validate(saved)
        validate_experiment(detail, request)
        with self.lock, self.store.lock, self.store.connect() as db:
            if not db.execute(
                "SELECT 1 FROM answers WHERE id=?", (answer_id,)
            ).fetchone():
                raise KeyError("Saved answer was removed")
            if self.stopped.is_set():
                raise RuntimeError("Explanation worker is stopping")
            if (
                db.execute(
                    "SELECT count(*) FROM explanation_jobs WHERE state IN ('queued','running')"
                ).fetchone()[0]
                >= 8
            ):
                raise RuntimeError("Explanation queue is full")
            job_id = uuid.uuid4().hex
            db.execute(
                "INSERT INTO explanation_jobs VALUES(?,?,?,?,?,?,?)",
                (
                    job_id,
                    answer_id,
                    "queued",
                    datetime.now(UTC).isoformat(),
                    request.model_dump_json(),
                    None,
                    None,
                ),
            )
        self.executor.submit(self._run, job_id, detail, request)
        return job_id

    def _run(self, job_id, detail, request):
        with self.store.connect() as db:
            changed = db.execute(
                "UPDATE explanation_jobs SET state='running' WHERE id=? AND state='queued'",
                (job_id,),
            ).rowcount
        if not changed:
            return
        result, error, state = None, None, "completed"
        try:
            verifier = self.verifier
            if verifier is None:
                settings = detail.snapshot.verifier_settings
                if settings["kind"] == "LLMVerifier":
                    verifier = LLMVerifier(settings["model"])
                elif settings["kind"] == "NLIVerifier":
                    if not settings.get("revision"):
                        raise ExperimentError("Original NLI weight revision is unknown")
                    verifier = NLIVerifier(
                        model=settings["model"],
                        revision=settings["revision"],
                        threshold=settings["threshold"],
                    )
                else:
                    verifier = configured_verifier()
            if (
                verifier.identity != detail.snapshot.verifier_settings["model"]
                or verifier.version != detail.snapshot.verifier_settings["version"]
            ):
                raise ExperimentError("Original verifier configuration is unavailable")
            if hasattr(verifier, "configuration"):
                actual = verifier.configuration()
                if any(
                    detail.snapshot.verifier_settings.get(key) != value
                    for key, value in actual.items()
                ):
                    raise ExperimentError("Original verifier settings are unavailable")
            if (
                self.generator is generate_draft
                and detail.snapshot.generation_settings.get("prompt_version")
                != PROMPT_VERSION
            ):
                raise ExperimentError(
                    "Original generation prompt version is unavailable"
                )
            manager = self

            class Cancellation:
                def is_set(self):
                    if manager.stopped.is_set():
                        return True
                    with manager.store.connect() as db:
                        row = db.execute(
                            "SELECT state FROM explanation_jobs WHERE id=?", (job_id,)
                        ).fetchone()
                    return row is None or row[0] != "running"

            def progress(value):
                with self.store.connect() as db:
                    db.execute(
                        "UPDATE explanation_jobs SET result=? WHERE id=? AND state='running'",
                        (json.dumps(value), job_id),
                    )

            result = run_experiment(
                detail, request, self.generator, verifier, Cancellation(), progress
            )
        except ExperimentError as exc:
            result, error, state = (
                exc.diagnostics,
                str(exc),
                "incomplete" if self.stopped.is_set() else "failed",
            )
        except Exception:  # noqa: BLE001 - persist worker failure without leaking provider text
            error, state = (
                "Explanation worker failed; original answer remains available",
                "failed",
            )
        with self.store.connect() as db:
            db.execute(
                "UPDATE explanation_jobs SET state=?,result=?,error=? WHERE id=? AND state='running'",
                (
                    state,
                    json.dumps(result) if result is not None else None,
                    error,
                    job_id,
                ),
            )

    def get(self, job_id):
        with self.store.connect() as db:
            row = db.execute(
                "SELECT id,answer_id,state,created_at,request,result,error FROM explanation_jobs WHERE id=?",
                (job_id,),
            ).fetchone()
        return (
            {
                "id": row[0],
                "answer_id": row[1],
                "state": row[2],
                "created_at": row[3],
                "request": json.loads(row[4]),
                "result": json.loads(row[5]) if row[5] else None,
                "error": row[6],
            }
            if row
            else None
        )

    def list_for_answer(self, answer_id):
        with self.store.connect() as db:
            if not db.execute(
                "SELECT 1 FROM answers WHERE id=?", (answer_id,)
            ).fetchone():
                raise KeyError("Saved answer not found")
            return [
                {
                    "id": row[0],
                    "state": row[1],
                    "created_at": row[2],
                    "request": json.loads(row[3]),
                }
                for row in db.execute(
                    "SELECT id,state,created_at,request FROM explanation_jobs WHERE answer_id=? ORDER BY created_at DESC LIMIT 20",
                    (answer_id,),
                )
            ]

    def close(self):
        self.stopped.set()
        with self.store.connect() as db:
            db.execute(
                "UPDATE explanation_jobs SET state='incomplete',error='Worker shut down before completion' WHERE state IN ('queued','running')"
            )
        self.executor.shutdown(wait=False, cancel_futures=True)
