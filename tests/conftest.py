import asyncio
import socket
import threading
import time

import pytest
import uvicorn

from agent import graph
from tests.fake_vllm import create_app, echo_context


@pytest.fixture
def fake_model(monkeypatch):
    """Start a fake vLLM on a free port and point the agent at it."""
    servers = []

    def start(reply=echo_context):
        app = create_app(reply)
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="critical"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        servers.append((server, thread))
        deadline = time.time() + 10
        while not server.started:
            assert time.time() < deadline, "fake model server did not start"
            time.sleep(0.01)
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
        monkeypatch.setattr(graph, "VLLM_BASE_URL", url)
        monkeypatch.setattr("gateway.main.VLLM_BASE_URL", url)
        return app

    yield start
    for server, thread in servers:
        server.should_exit = True
        thread.join(timeout=5)


@pytest.fixture
def dead_model(monkeypatch):
    """Point the agent at a port nothing is listening on."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
    monkeypatch.setattr(graph, "VLLM_BASE_URL", url)
    monkeypatch.setattr("gateway.main.VLLM_BASE_URL", url)
    return url


@pytest.fixture
def ask():
    def run(goal, **kwargs):
        return asyncio.run(graph.run_agent(task_id="test", goal=goal, **kwargs))

    return run
