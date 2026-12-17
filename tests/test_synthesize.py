import json

from agent import graph
from agent.subagents.clients import DOMAIN_CLIENTS

RETRY_INSTRUCTION = "Be more specific"


def system_prompts(app):
    return [request["messages"][0]["content"] for request in app.state.requests]


def test_prompt_carries_results_errors_and_platform_context(monkeypatch, fake_model, ask):
    async def broken(goal):
        raise RuntimeError("down for maintenance")

    monkeypatch.setitem(DOMAIN_CLIENTS, "payments", broken)
    app = fake_model()

    state = ask("Did the truck driver pay?")

    [prompt] = system_prompts(app)
    print("\n" + prompt)
    lines = prompt.splitlines()
    vehicle = next(line for line in lines if line.startswith("- vehicle: "))
    assert json.loads(vehicle.removeprefix("- vehicle: ")) == state["domain_results"]["vehicle"]
    assert "- payments: call failed: RuntimeError: down for maintenance" in lines
    platform = next(line for line in lines if line.startswith("Platform context: "))
    assert json.loads(platform.removeprefix("Platform context: ")) == state["platform_context"]
    assert RETRY_INSTRUCTION not in prompt


def test_request_passes_goal_and_generation_settings(fake_model, ask):
    app = fake_model()
    ask("Where is truck 12?", max_tokens=99, temperature=0.1)
    [request] = app.state.requests
    assert request["model"] == graph.VLLM_MODEL
    assert request["messages"][1] == {"role": "user", "content": "Where is truck 12?"}
    assert (request["max_tokens"], request["temperature"]) == (99, 0.1)


def test_retry_tells_the_model_what_was_wrong(fake_model, ask):
    app = fake_model(lambda messages: "I had a look at it and everything seems fine.")
    ask("Where is the truck?")
    first, second = system_prompts(app)
    assert RETRY_INSTRUCTION not in first
    assert RETRY_INSTRUCTION in second
    assert "does not use the results from vehicle" in second


def test_retry_can_recover(fake_model, ask):
    def vague_then_specific(messages):
        if RETRY_INSTRUCTION in messages[0]["content"]:
            return "TRK-104 is at the Pune depot with 37% fuel."
        return "I had a look at it and everything seems fine."

    fake_model(vague_then_specific)
    state = ask("Where is the truck?")
    assert state["retry_count"] == 1
    assert state["verifier_passed"] and state["verifier_reasons"] == []
    assert state["answer"].startswith("TRK-104")


def test_server_error_body_reaches_the_caller(fake_model, ask):
    def explode(messages):
        raise RuntimeError

    fake_model(explode)
    state = ask("Where is the truck?")
    assert state["model_error"].startswith("HTTP 500 from model server: Internal Server Error")
