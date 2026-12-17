import asyncio
import time

import pytest

from agent import graph
from agent.subagents.clients import DOMAIN_CLIENTS

ALL_DOMAINS_GOAL = "Fleet payment code is out of sync across the cluster"


def client_taking(seconds):
    async def client(goal):
        await asyncio.sleep(seconds)
        return {"note": "finished"}

    return client


def test_domains_and_platform_tool_run_concurrently(monkeypatch, fake_model, ask):
    delay = 0.4
    for domain in DOMAIN_CLIENTS:
        monkeypatch.setitem(DOMAIN_CLIENTS, domain, client_taking(delay))

    def slow_platform_tool(goal):
        time.sleep(delay)  # blocking on purpose, like a real nvidia-smi call
        return {"source": "platform"}

    monkeypatch.setattr(graph, "fake_context_tool", slow_platform_tool)
    fake_model()

    state = ask(ALL_DOMAINS_GOAL)

    took = state["timings_ms"]["dispatch"]
    print(f"\n5 calls of {delay * 1000:.0f}ms: {took:.0f}ms (sequential: {5 * delay * 1000:.0f}ms)")
    assert len(state["domain_results"]) == 4
    assert state["platform_context"] == {"source": "platform"}
    assert delay * 1000 * 0.95 <= took < 2 * delay * 1000


def test_broken_and_hung_domains_do_not_affect_the_rest(monkeypatch, fake_model, ask):
    async def broken(goal):
        raise RuntimeError("payments API exploded")

    monkeypatch.setitem(DOMAIN_CLIENTS, "payments", broken)
    monkeypatch.setitem(DOMAIN_CLIENTS, "code", client_taking(30))
    monkeypatch.setattr(graph, "DOMAIN_TOOL_TIMEOUT_SECONDS", 0.3)
    fake_model()

    state = ask(ALL_DOMAINS_GOAL)

    print(f"\ndomain_errors: {state['domain_errors']}")
    assert state["domain_errors"] == {
        "payments": "call failed: RuntimeError: payments API exploded",
        "code": "call exceeded 0.3s timeout",
    }
    assert set(state["domain_results"]) == {"vehicle", "distributed_context"}
    assert state["platform_context"] is not None
    assert state["answer"] and state["verifier_passed"]
    assert state["timings_ms"]["dispatch"] < 1000


@pytest.mark.parametrize("bad_result", [None, ["a", "list"], "text"])
def test_wrong_return_type_is_a_domain_error(monkeypatch, fake_model, ask, bad_result):
    async def client(goal):
        return bad_result

    monkeypatch.setitem(DOMAIN_CLIENTS, "vehicle", client)
    fake_model()
    state = ask("Where is truck 12?")
    assert "expected dict" in state["domain_errors"]["vehicle"]


def test_unregistered_domain_is_a_domain_error(monkeypatch, fake_model, ask):
    monkeypatch.delitem(DOMAIN_CLIENTS, "vehicle")
    fake_model()
    state = ask("Did the truck driver pay?")
    assert "KeyError" in state["domain_errors"]["vehicle"]
    assert "payments" in state["domain_results"]


def test_exception_without_a_message_is_still_named(monkeypatch, fake_model, ask):
    async def client(goal):
        raise ConnectionResetError

    monkeypatch.setitem(DOMAIN_CLIENTS, "vehicle", client)
    fake_model()
    state = ask("Where is truck 12?")
    assert state["domain_errors"]["vehicle"] == "call failed: ConnectionResetError"


def test_platform_tool_timeout_still_gives_an_answer(monkeypatch, fake_model, ask):
    monkeypatch.setattr(graph, "TOOL_TIMEOUT_SECONDS", 0)
    fake_model()
    state = ask("Where is truck 12?")
    assert state["platform_context"] is None
    assert state["platform_error"] == "call exceeded 0s timeout"
    assert "vehicle" in state["domain_results"]
    assert state["verifier_passed"]


def test_no_domains_still_gets_platform_context(fake_model, ask):
    fake_model()
    state = ask("Summarize current GPU utilization")
    assert state["domains"] == [] and state["domain_results"] == {}
    assert state["platform_context"]["source"] == "fake_context_tool"
    assert state["verifier_passed"]
