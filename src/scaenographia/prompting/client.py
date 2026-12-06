"""Local vision-language model via the vLLM server (OpenAI-compatible). No hosted APIs.

Output is constrained twice: vLLM decodes against an OpenAI strict JSON schema
(tool_choice="required" for tool calls, response_format json_schema for extraction), then
pydantic validates. A response that still fails validation is sent back once with the error.
"""

import base64
import json
import logging
import mimetypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, get_args

from openai import OpenAI
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

Message = dict[str, Any]
NO_THINKING = {
    "chat_template_kwargs": {"enable_thinking": False}
}  # direct, fast answers


class LLMError(RuntimeError):
    """The LLM was unreachable or produced unusable output twice."""


def make_client() -> OpenAI:
    base_url = os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    return OpenAI(
        base_url=base_url, api_key="local-vllm-no-key", timeout=120, max_retries=0
    )


def _model() -> str:
    return os.environ.get("LLM_MODEL", "scaenographia")


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema in OpenAI strict form: every object closed
    (additionalProperties false) with every property required; a field that had a default
    becomes nullable instead, and null means "use the default" (see _drop_nulls)."""

    def walk(node: Any) -> Any:
        if isinstance(node, list):
            return [walk(n) for n in node]
        if not isinstance(node, dict):
            return node
        out = {k: walk(v) for k, v in node.items() if k != "default"}
        if out.get("type") == "object" and "properties" in out:
            required = set(node.get("required", []))
            for name, prop in out["properties"].items():
                if name not in required and not _nullable(prop):
                    out["properties"][name] = {"anyOf": [prop, {"type": "null"}]}
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        return out

    return walk(model.model_json_schema())


def _nullable(prop: dict[str, Any]) -> bool:
    return prop.get("type") == "null" or any(
        o.get("type") == "null" for o in prop.get("anyOf", [])
    )


def _drop_nulls(value: Any) -> Any:
    # shortcut: drops every null, so a required field typed `X | None` with no default can't
    # be set to null; give such fields a default of None.
    if isinstance(value, dict):
        return {k: _drop_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_nulls(v) for v in value]
    return value


def _decode_nested(args: dict[str, Any], model: type[BaseModel]) -> dict[str, Any]:
    """Some models send a nested object argument as a JSON string; decode it where the field
    cannot be a string."""
    out = dict(args)
    for name, field in model.model_fields.items():
        v = out.get(name)
        if not (isinstance(v, str) and v.lstrip()[:1] in ("{", "[")):
            continue
        ann = field.annotation
        if ann is str or str in get_args(ann):
            continue
        try:
            out[name] = json.loads(v)
        except ValueError:
            pass  # leave it for validation to reject
    return out


def image_part(image: str | Path | bytes, mime: str = "image/png") -> dict[str, Any]:
    """An image content part as a base64 data URL (the server never fetches files or URLs)."""
    if not isinstance(image, bytes):
        mime = mimetypes.guess_type(str(image))[0] or mime
        image = Path(image).read_bytes()
    url = f"data:{mime};base64,{base64.b64encode(image).decode()}"
    return {"type": "image_url", "image_url": {"url": url}}


def user_message(text: str, images: list[str | Path | bytes] | None = None) -> Message:
    if not images:
        return {"role": "user", "content": text}
    return {
        "role": "user",
        "content": [{"type": "text", "text": text}, *map(image_part, images)],
    }


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args: type[BaseModel]

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": strict_schema(self.args),
                "strict": True,
            },
        }


class ToolCall(NamedTuple):
    name: str
    args: BaseModel


def _create(client: OpenAI, **kwargs: Any) -> Any:
    try:
        return client.chat.completions.create(
            model=_model(), temperature=0, extra_body=NO_THINKING, **kwargs
        )
    except Exception as e:  # connection refused, server asleep, HTTP errors
        raise LLMError(f"local LLM request failed: {e}") from e


def _retry_note(error: Exception) -> Message:
    return {
        "role": "user",
        "content": f"That was invalid: {error}. Answer again, correctly.",
    }


def call_tools(
    messages: list[Message], tools: list[Tool], client: OpenAI | None = None
) -> list[ToolCall]:
    """One or more validated tool calls; the model must call at least one tool."""
    client = client or make_client()
    by_name = {t.name: t for t in tools}
    messages = list(messages)
    error: Exception | None = None
    for attempt in range(2):
        response = _create(
            client,
            messages=messages,
            tools=[t.spec() for t in tools],
            tool_choice="required",
        )
        message = response.choices[0].message
        calls = message.tool_calls or []
        try:
            if not calls:
                raise ValueError("no tool calls in the response")
            out = []
            for c in calls:
                tool = by_name.get(c.function.name)
                if tool is None:
                    raise ValueError(f"unknown tool {c.function.name!r}")
                args = _decode_nested(
                    _drop_nulls(json.loads(c.function.arguments)), tool.args
                )
                out.append(ToolCall(tool.name, tool.args.model_validate(args)))
            return out
        except (ValidationError, ValueError) as e:  # JSONDecodeError is a ValueError
            error = e
            log.warning("invalid tool calls (attempt %d): %s", attempt + 1, e)
            if calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": message.content or "",
                        "tool_calls": [
                            {
                                "id": c.id,
                                "type": "function",
                                "function": {
                                    "name": c.function.name,
                                    "arguments": c.function.arguments,
                                },
                            }
                            for c in calls
                        ],
                    }
                )
                messages += [
                    {"role": "tool", "tool_call_id": c.id, "content": "rejected"}
                    for c in calls
                ]
            messages.append(_retry_note(e))
    raise LLMError(f"the LLM produced invalid tool calls twice: {error}")


def extract_json[T: BaseModel](
    messages: list[Message], schema: type[T], client: OpenAI | None = None
) -> T:
    """A validated instance of `schema`, decoded under its strict JSON schema."""
    client = client or make_client()
    fmt = {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": strict_schema(schema),
            "strict": True,
        },
    }
    messages = list(messages)
    error: Exception | None = None
    for attempt in range(2):
        response = _create(client, messages=messages, response_format=fmt)
        content = response.choices[0].message.content or ""
        try:
            return schema.model_validate(_drop_nulls(json.loads(content)))
        except (ValidationError, ValueError) as e:
            error = e
            log.warning("invalid JSON (attempt %d): %s", attempt + 1, e)
            messages += [{"role": "assistant", "content": content}, _retry_note(e)]
    raise LLMError(f"the LLM produced invalid JSON twice: {error}")
