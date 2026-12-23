"""Export deterministic target schemas and illustrative fixtures; --check detects drift."""

import argparse
import hashlib
import json
from pathlib import Path

from backend.contracts import (
    AnswerDetail,
    AnswerV1,
    Claim,
    DocumentVersion,
    Draft,
    EvidenceSnapshot,
    EvidenceSpan,
    ExplanationRequest,
    Passage,
    QueryResponse,
    Verification,
    VerifiedQueryRequest,
)

ROOT = Path(__file__).resolve().parents[1]


def examples():
    text = "Employees receive 18 days of annual leave."
    span = {
        "passage_id": "policy-v1:0",
        "start": 0,
        "end": len(text),
        "quote": text,
        "role": "support",
    }
    claim = {
        "claim_id": "leave",
        "text": text,
        "type": "direct",
        "evidence": [span],
        "requested_question_facet": "annual leave",
    }
    verification = {
        "status": "supported",
        "reason": "Illustrative fixture label; no verifier was run.",
        "relevant_spans": [span],
        "deterministic_checks": {"span_alignment": True},
        "verifier_id": "fixture-only",
        "verifier_version": "1",
        "raw_diagnostic_scores": {},
    }
    assessed = {"claim": claim, "verification": verification}
    base = {
        "api_version": "1.0",
        "answer_id": "illustration-1",
        "original_question": "How much annual and parental leave is provided?",
        "evidence_snapshot_id": "illustrative-snapshot-1",
        "published_claims": [assessed],
        "withheld_claims": [],
        "status": "partial",
        "unmet_facets": ["parental leave"],
        "usage": {},
        "stage_timings_ms": {},
        "failure_reason": None,
        "published_text": text + " [1]",
    }
    unavailable = {
        "claim": {**claim, "claim_id": "unverified-leave"},
        "verification": {
            **verification,
            "status": "verification_unavailable",
            "reason": "Illustrative verifier timeout.",
            "deterministic_checks": {},
        },
    }
    return {
        "scope": "Synthetic contract examples only. No generation or semantic verification was run.",
        "document_version": {
            "document_id": "policy",
            "version_id": "policy-v1",
            "content_digest": hashlib.sha256(text.encode()).hexdigest(),
            "filename": "policy.txt",
            "title": "Illustrative policy",
            "extraction_version": "fixture-1",
            "imported_at": "2026-12-23T00:00:00Z",
        },
        "passage": {
            "passage_id": "policy-v1:0",
            "document_id": "policy",
            "version_id": "policy-v1",
            "page": 1,
            "start": 0,
            "end": len(text),
            "token_count": 10,
            "text": text,
            "text_digest": hashlib.sha256(text.encode()).hexdigest(),
            "tokenizer_version": "fixture-only",
            "embedding_version": "fixture-only",
        },
        "answers": {
            "partial": base,
            "answered": {
                **base,
                "original_question": "How much annual leave is provided?",
                "status": "answered",
                "unmet_facets": [],
            },
            "abstained": {
                **base,
                "status": "abstained",
                "published_claims": [],
                "published_text": None,
                "withheld_claims": [
                    {
                        "claim": claim,
                        "verification": {
                            **verification,
                            "status": "insufficient_evidence",
                            "reason": "Illustrative insufficient evidence label.",
                        },
                    }
                ],
                "unmet_facets": ["annual leave", "parental leave"],
            },
            "failed": {
                **base,
                "status": "failed",
                "published_claims": [],
                "published_text": None,
                "withheld_claims": [unavailable],
                "unmet_facets": ["annual leave", "parental leave"],
                "failure_reason": "Illustrative verifier infrastructure failure.",
            },
        },
    }


def exports():
    fixtures = examples()
    DocumentVersion.model_validate(fixtures["document_version"])
    Passage.model_validate(fixtures["passage"])
    for answer in fixtures["answers"].values():
        AnswerV1.model_validate(answer)
    models = (
        DocumentVersion,
        Passage,
        EvidenceSpan,
        Claim,
        Verification,
        AnswerV1,
        QueryResponse,
        AnswerDetail,
        Draft,
        EvidenceSnapshot,
        ExplanationRequest,
        VerifiedQueryRequest,
    )
    return {
        "docs/contracts/schemas.json": {
            m.__name__: m.model_json_schema() for m in models
        },
        "docs/contracts/examples.json": fixtures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, data in exports().items():
        path = ROOT / name
        content = json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Contract export is stale: {name}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        print(f"{'Checked' if args.check else 'Wrote'} {name}")


if __name__ == "__main__":
    main()
