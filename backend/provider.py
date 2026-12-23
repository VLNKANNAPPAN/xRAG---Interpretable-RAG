"""One metered structured provider call, with bounded timeout and no silent fallback."""

import copy
import json
import os

from openai import OpenAI

from backend.generation.generator import ProviderError


def strict_schema(model, source_ids=()):
    schema = copy.deepcopy(model.model_json_schema())

    def visit(node):
        if isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
                if source_ids and "source_id" in node["properties"]:
                    node["properties"]["source_id"] = {
                        "type": "string",
                        "enum": list(source_ids),
                    }
                    # Exact offsets are computed by application code from a unique
                    # verbatim quote; a text model is not a character counter.
                    for key in ("start", "end"):
                        if key in node["properties"]:
                            node["properties"][key] = {"type": "null"}
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(schema)
    return schema


def structured_call(system, payload, response_model, name, model=None, source_ids=()):
    if not os.getenv("GROQ_API_KEY"):
        raise ProviderError("GROQ_API_KEY is not configured", kind="not_configured")
    usage = {"provider_calls_attempted": 1}
    try:
        with OpenAI(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
            timeout=float(os.getenv("XRAG_PROVIDER_TIMEOUT_SECONDS", "20")),
            max_retries=0,
        ) as client:
            response = client.chat.completions.create(
                model=model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                temperature=0,
                max_tokens=3000,
                reasoning_effort="low",
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": name,
                        "strict": True,
                        "schema": strict_schema(response_model, source_ids),
                    },
                },
                messages=[
                    {"role": "system", "content": system},
                    {
                        "role": "user",
                        "content": json.dumps(payload, ensure_ascii=False),
                    },
                ],
            )
        usage["provider_calls"] = 1
        if response.usage:
            usage.update(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            )
        if response.choices[0].finish_reason != "stop":
            raise ProviderError(
                "Provider did not complete its structured response", usage
            )
        return response_model.model_validate_json(
            response.choices[0].message.content
        ), usage
    except ProviderError:
        raise
    except Exception as exc:
        # Provider exception strings may contain credentials or private document text.
        usage["provider_calls_failed"] = 1
        if "total_tokens" not in usage:
            usage["usage_unavailable_calls"] = 1
        status = getattr(exc, "status_code", None)
        kind = (
            "rate_limit"
            if status == 429
            else "authentication"
            if status == 401
            else "model_unavailable"
            if status == 404
            else "invalid_or_unavailable"
        )
        raise ProviderError(
            "Structured provider call failed or returned invalid data", usage, kind=kind
        ) from exc
