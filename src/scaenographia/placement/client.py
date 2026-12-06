"""Prompt -> validated tool calls, via the local vLLM server (OpenAI-compatible; no hosted APIs)."""

import logging
import os

from openai import OpenAI
from pydantic import ValidationError

from scaenographia.placement.solver import CatalogItem
from scaenographia.placement.tools import build_tools, parse_call
from scaenographia.scene.legacy import Scene

log = logging.getLogger(__name__)

SYSTEM = """You furnish a house by calling tools. Never invent coordinates: choose a room, a relation
and its target, and a deterministic solver computes the exact position.
Compass: north is up on the plan (-y), south +y, east +x, west -x.
Call one tool per requested change, in order. Use only the ids listed below.

{summary}"""


class LLMError(RuntimeError):
    """The LLM was unreachable or produced unusable tool calls twice."""


def make_client() -> OpenAI:
    base_url = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    return OpenAI(
        base_url=base_url, api_key="local-vllm-no-key", timeout=120, max_retries=0
    )


def scene_summary(scene: Scene) -> str:
    lines = ["Rooms:"]
    for r in scene.rooms:
        xs = [p[0] for p in r.polygon]
        ys = [p[1] for p in r.polygon]
        lines.append(
            f"- {r.id} ({r.label}): {max(xs) - min(xs):.1f} m east-west x {max(ys) - min(ys):.1f} m north-south"
        )
    lines.append("Objects:" if scene.objects else "Objects: none yet")
    for o in scene.objects:
        lines.append(
            f"- {o.id}: {o.category} in {o.room_id or 'unknown room'}, "
            f"{o.bbox[0]:.2f} x {o.bbox[1]:.2f} x {o.bbox[2]:.2f} m, yaw {o.yaw_deg:.0f} deg"
        )
    return "\n".join(lines)


def plan_edits(
    prompt: str,
    scene: Scene,
    catalog: dict[str, CatalogItem],
    client: OpenAI | None = None,
):
    """Ask the LLM for tool calls; validate them; retry once with the error if they are invalid."""
    client = client or make_client()
    model = os.environ.get("LLM_MODEL", "scaenographia")
    messages = [
        {"role": "system", "content": SYSTEM.format(summary=scene_summary(scene))},
        {"role": "user", "content": prompt},
    ]
    tools = build_tools(scene, sorted(catalog))
    error = None
    for attempt in range(2):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="required",  # vLLM constrains decoding to the schemas; "auto" would not
                temperature=0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception as e:  # connection refused, server asleep, HTTP errors
            raise LLMError(f"local LLM request failed: {e}") from e
        message = response.choices[0].message
        try:
            if not message.tool_calls:
                raise ValueError("no tool calls in the response")
            return [
                parse_call(c.function.name, c.function.arguments)
                for c in message.tool_calls
            ]
        except (
            ValidationError,
            ValueError,
            TypeError,
        ) as e:  # JSONDecodeError is a ValueError
            error = e
            log.warning("invalid tool calls (attempt %d): %s", attempt + 1, e)
            if message.tool_calls:
                messages += [
                    {
                        "role": "assistant",
                        "content": message.content or "",
                        "tool_calls": _dump(message.tool_calls),
                    },
                    *[
                        {"role": "tool", "tool_call_id": c.id, "content": "rejected"}
                        for c in message.tool_calls
                    ],
                ]
            messages.append(
                {
                    "role": "user",
                    "content": f"Those tool calls were invalid: {e}. Call the tools again, correctly.",
                }
            )
    raise LLMError(f"the LLM produced invalid tool calls twice: {error}")


def _dump(tool_calls) -> list[dict]:
    return [
        {
            "id": c.id,
            "type": "function",
            "function": {"name": c.function.name, "arguments": c.function.arguments},
        }
        for c in tool_calls or []
    ]
