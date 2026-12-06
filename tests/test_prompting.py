"""prompting/client.py against a mocked vLLM server (OpenAI wire format over httpx2)."""

import base64
import json
from typing import Literal

import httpx2
import pytest
from openai import OpenAI
from pydantic import BaseModel, Field

from scaenographia.prompting.client import (
    LLMError,
    Tool,
    call_tools,
    extract_json,
    image_part,
    strict_schema,
    user_message,
)


class Size(BaseModel):
    w: float
    d: float = 0.6


class Place(BaseModel):
    category: Literal["sofa", "lamp"]
    room: str
    size: Size | None = None
    tags: list[str] = Field(default_factory=list)


TOOL = Tool("place", "Place an item.", Place)


class Server:
    """Answers chat completions from a queue; records every request body."""

    def __init__(self, *answers: dict | Exception) -> None:
        self.answers = list(answers)
        self.requests: list[dict] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(json.loads(request.content))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return httpx2.Response(200, json=answer)

    def client(self) -> OpenAI:
        transport = httpx2.MockTransport(self.handle)
        return OpenAI(
            base_url="http://llm.test/v1",
            api_key="x",
            max_retries=0,
            http_client=httpx2.Client(transport=transport),
        )


def completion(content: str | None = None, *calls: tuple[str, str]) -> dict:
    tool_calls = [
        {"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": a}}
        for i, (n, a) in enumerate(calls)
    ]
    message = {
        "role": "assistant",
        "content": content,
        "tool_calls": tool_calls or None,
    }
    return {
        "id": "r",
        "object": "chat.completion",
        "created": 0,
        "model": "scaenographia",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
    }


GOOD = json.dumps({"category": "sofa", "room": "living", "size": None, "tags": None})


def _objects(node):
    if isinstance(node, dict):
        if node.get("type") == "object":
            yield node
        for v in node.values():
            yield from _objects(v)
    elif isinstance(node, list):
        for v in node:
            yield from _objects(v)


def test_strict_schema_closes_objects_and_makes_optionals_nullable():
    schema = strict_schema(Place)
    objects = list(_objects(schema))
    assert len(objects) == 2  # Place and Size (in $defs)
    for obj in objects:
        assert obj["additionalProperties"] is False
        assert obj["required"] == list(obj["properties"])
    assert "default" not in json.dumps(schema)
    props = schema["properties"]
    assert props["category"] == {
        "enum": ["sofa", "lamp"],
        "title": "Category",
        "type": "string",
    }
    assert {"type": "null"} in props["tags"]["anyOf"]  # had a default: now nullable
    assert (
        props["size"]["anyOf"].count({"type": "null"}) == 1
    )  # already nullable: unchanged
    size = schema["$defs"]["Size"]["properties"]
    assert size["w"] == {"title": "W", "type": "number"}
    assert {"type": "null"} in size["d"]["anyOf"]


def test_call_tools_constrains_and_parses():
    server = Server(completion(None, ("place", GOOD)))
    [call] = call_tools([user_message("a sofa")], [TOOL], client=server.client())
    assert call.name == "place" and call.args == Place(category="sofa", room="living")
    req = server.requests[0]
    assert req["tool_choice"] == "required" and req["temperature"] == 0
    assert req["tools"][0]["function"]["strict"] is True
    assert req["tools"][0]["function"]["parameters"] == strict_schema(Place)
    assert req["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize(
    "bad",
    [
        ("place", json.dumps({"category": "throne", "room": "x"})),  # not in the enum
        ("place", "{not json"),
        ("teleport", GOOD),  # unknown tool
    ],
)
def test_call_tools_retries_once_with_the_error(bad):
    server = Server(completion(None, bad), completion(None, ("place", GOOD)))
    assert (
        len(call_tools([user_message("a sofa")], [TOOL], client=server.client())) == 1
    )
    retry = server.requests[1]["messages"]
    assert [m["role"] for m in retry] == ["user", "assistant", "tool", "user"]
    assert "invalid" in retry[-1]["content"]


def test_call_tools_gives_up_after_two_failures_or_no_server():
    server = Server(completion("hi"), completion(None, ("place", "{}")))
    with pytest.raises(LLMError, match="invalid tool calls twice"):
        call_tools([user_message("x")], [TOOL], client=server.client())
    down = Server(httpx2.ConnectError("refused"))
    with pytest.raises(LLMError, match="request failed"):
        call_tools([user_message("x")], [TOOL], client=down.client())


def test_extract_json_uses_response_format_and_retries():
    server = Server(completion('{"w": "wide"}'), completion('{"w": 1.2, "d": null}'))
    assert extract_json([user_message("size?")], Size, client=server.client()) == Size(
        w=1.2
    )
    fmt = server.requests[0]["response_format"]
    assert fmt == {
        "type": "json_schema",
        "json_schema": {"name": "Size", "schema": strict_schema(Size), "strict": True},
    }
    assert server.requests[1]["messages"][-2] == {
        "role": "assistant",
        "content": '{"w": "wide"}',
    }


def test_images_go_as_base64_data_urls(tmp_path):
    png = tmp_path / "chair.png"
    png.write_bytes(b"\x89PNG fake")
    msg = user_message("like this", [png, b"raw"])
    text, from_path, from_bytes = msg["content"]
    assert text == {"type": "text", "text": "like this"}
    url = from_path["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == b"\x89PNG fake"
    assert from_bytes == image_part(b"raw")
