import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.graph import AgentState
from gateway import main

client = TestClient(main.app)
GOAL = "Did the truck driver pay?"


def invoke(**body):
    return client.post("/v1/agent/invoke", json={"goal": GOAL, **body})


def test_response_fields_all_come_from_the_graph(fake_model, ask):
    """Compare names against what run_agent really returns, not just the type."""
    fake_model()
    from_graph = set(main.AgentTaskResponse.model_fields) - {"latency_ms"}
    assert from_graph <= set(ask(GOAL))
    request_only = {"goal", "max_tokens", "temperature"}
    assert set(AgentState.__annotations__) - from_graph == request_only


def test_stale_field_fails_loudly(monkeypatch):
    async def graph_without_answer(**kwargs):
        return {"task_id": "x"}

    monkeypatch.setattr(main, "run_agent", graph_without_answer)
    with pytest.raises(KeyError):
        invoke()


def test_invoke_end_to_end(fake_model):
    fake_model()
    response = invoke(task_id="trace-1")
    assert response.status_code == 200
    body = response.json()
    assert body["task_id"] == "trace-1"
    assert body["domains"] == ["vehicle", "payments"]
    assert body["domain_results"]["vehicle"]["placeholder"] is True
    assert "TRK-104" in body["answer"] and "TXN-88213" in body["answer"]
    assert body["platform_context"]["source"] == "fake_context_tool"
    assert body["verifier_passed"] is True
    assert body["domain_errors"] == {} and body["verifier_reasons"] == []
    assert body["platform_error"] is None and body["model_error"] is None
    assert body["retry_count"] == 0
    assert set(body["timings_ms"]) == {"route", "dispatch", "synthesize", "verify"}


def test_invoke_with_model_down_explains_itself(dead_model):
    response = invoke()
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] is None and body["verifier_passed"] is False
    assert "ConnectError" in body["model_error"] and body["retry_count"] == 1


def test_health(fake_model):
    fake_model()
    body = client.get("/health").json()
    assert body["gateway"] == "ok" and body["vllm_reachable"] is True and body["detail"] is None


def test_health_with_model_down(dead_model):
    body = client.get("/health").json()
    assert body["vllm_reachable"] is False
    # Windows can time out connecting to a dead port where Linux is refused.
    assert body["detail"].startswith(("ConnectError", "ConnectTimeout"))
    assert not body["detail"].endswith(": ")


@pytest.mark.parametrize("bad", [{"goal": ""}, {"max_tokens": 0}, {"temperature": 3}])
def test_invalid_requests_are_rejected(bad):
    assert invoke(**bad).status_code == 422


def test_readme_matches_the_api(fake_model):
    readme = (Path(__file__).parent.parent / "README.md").read_text(encoding="utf-8")
    blocks = [json.loads(b) for b in re.findall(r"```json\n(.*?)```", readme, re.DOTALL)]
    documented = {frozenset(block) for block in blocks}
    fake_model()
    assert frozenset(invoke().json()) in documented
    assert frozenset(client.get("/health").json()) in documented
