"""
Stand-in for vLLM's OpenAI-compatible API, so the agent runs without a GPU.

By default it answers by echoing the context lines out of the system prompt,
which shows what actually reached the model. It is not a language model, and
latency measured against it says nothing about GPU performance.

Run it on its own:
    python -m tests.fake_vllm --port 8000
"""

from __future__ import annotations

import argparse
import time
from typing import Callable, Optional

import uvicorn
from fastapi import FastAPI, Request


def echo_context(messages: list[dict]) -> str:
    system = messages[0]["content"]
    context = [
        line for line in system.splitlines()
        if line.startswith(("- ", "Platform context"))
    ]
    return "Based on the context I was given: " + " ".join(context)


def create_app(reply: Callable[[list[dict]], Optional[str]] = echo_context) -> FastAPI:
    app = FastAPI()
    app.state.requests = []  # every chat payload received, for assertions

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": "fake-model", "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        payload = await request.json()
        app.state.requests.append(payload)
        content = reply(payload["messages"])
        return {
            "id": "chatcmpl-fake",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    uvicorn.run(create_app(), host="127.0.0.1", port=parser.parse_args().port)
