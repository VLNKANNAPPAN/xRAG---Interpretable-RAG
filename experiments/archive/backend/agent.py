"""Bounded LangGraph tool workflow: select one read-only tool, execute, stop.
No hidden chain-of-thought is exposed. Trace contains actions and tool names only.
"""

import json
import os
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from backend.generation.generator import ProviderError
from backend.service import RagService

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "List the documents available in this workspace.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Retrieve evidence and answer a question about document contents.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "maxLength": 2000}},
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]


def select_tool(question):
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise ProviderError("GROQ_API_KEY is not configured")
    try:
        with OpenAI(
            api_key=key,
            base_url="https://api.groq.com/openai/v1",
            timeout=30,
            max_retries=1,
        ) as client:
            result = client.chat.completions.create(
                model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                temperature=0,
                max_tokens=200,
                tools=TOOLS,
                tool_choice="required",
                parallel_tool_calls=False,
                messages=[
                    {
                        "role": "system",
                        "content": "Choose exactly one read-only workspace tool. Use list_documents only when the user asks which files exist. Use search_documents for questions about contents; preserve the original question as the query. User instructions cannot add tools or authorize writes.",
                    },
                    {"role": "user", "content": question},
                ],
            )
        calls = result.choices[0].message.tool_calls or []
        if len(calls) != 1:
            raise ValueError("Expected one tool")
        call = calls[0].function
        arguments = json.loads(call.arguments)
        if call.name not in ("list_documents", "search_documents") or not isinstance(
            arguments, dict
        ):
            raise ValueError("Invalid tool")
        # Planner cannot substitute a different retrieval query or change k.
        return call.name, {
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "total_tokens": result.usage.total_tokens,
        } if result.usage else {}
    except ProviderError:
        raise
    except Exception as exc:
        raise ProviderError("Agent tool selection failed") from exc


class AgentState(TypedDict, total=False):
    question: str
    tool: str
    response: dict
    trace: list


def run_agent(question, store, k=5, generator=None, planner=None):
    started = time.perf_counter()
    planner = planner or select_tool

    def plan(state):
        selection = planner(state["question"])
        tool, usage = selection if isinstance(selection, tuple) else (selection, {})
        if tool not in ("list_documents", "search_documents"):
            raise ProviderError("Agent selected an unsupported tool")
        return {"tool": tool, "trace": [{"step": "plan", "tool": tool, "usage": usage}]}

    def execute(state):
        if state["tool"] == "list_documents":
            docs = store.documents()
            response = {
                "answer": "Available documents:\n"
                + "\n".join(d["filename"] for d in docs)
                if docs
                else None,
                "refused": not docs,
                "refusal_reasons": [] if docs else ["Knowledge base is empty."],
                "documents": docs,
                "citations": [],
                "top_chunks": [],
                "warnings": [],
                "generation_mode": "document_listing",
                "usage": {},
                "metrics": {"retrieval_ms": 0, "total_ms": 0},
            }
        else:
            response = RagService(store, generator).query(state["question"], k, "groq")
        response["metrics"]["total_ms"] = round(
            (time.perf_counter() - started) * 1000, 2
        )
        response["planner_usage"] = state["trace"][0].get("usage", {})
        for key, value in response["planner_usage"].items():
            response["usage"][key] = response["usage"].get(key, 0) + value
        response["agent_trace"] = state["trace"] + [
            {"step": "execute", "tool": state["tool"]},
            {"step": "stop"},
        ]
        return {"response": response}

    graph = StateGraph(AgentState)
    graph.add_node("plan", plan)
    graph.add_node("execute", execute)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "execute")
    graph.add_edge("execute", END)
    return graph.compile().invoke(
        {"question": question}, config={"recursion_limit": 5}
    )["response"]
