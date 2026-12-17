import pytest

from agent import graph
from agent.verifier import (
    answer_has_substance,
    domain_context_appears_used,
    generation_succeeded,
    verify_answer,
)

GOAL = "Where is the truck and was the refund sent?"
VEHICLE = {"vehicle": {"vehicle_id": "TRK-104", "location": "Pune depot", "next_service_km": 1250}}
PAYMENTS = {"payments": {"transaction_id": "TXN-88213", "state": "refund pending"}}
GOOD_ANSWER = "TRK-104 is parked at the Pune depot."


def test_good_answer_passes_every_check():
    assert verify_answer(GOOD_ANSWER, None, VEHICLE, GOAL) == []


@pytest.mark.parametrize(
    "answer, error",
    [(None, "ConnectError"), (None, None), ("", None), ("  \n", None), (GOOD_ANSWER, "timed out")],
)
def test_generation_succeeded_fails(answer, error):
    assert not generation_succeeded(answer, error)
    [reason] = verify_answer(answer, error, VEHICLE, GOAL)
    assert reason.startswith("generation_succeeded: ") and len(reason) > 25


@pytest.mark.parametrize("answer", ["OK.", "TRK-104.", "TRK-104 TRK-104 TRK-104 TRK-104 TRK-104"])
def test_answer_has_substance_fails_alone(answer):
    """Each of these names the truck, so only the substance check should object."""
    assert not answer_has_substance(answer)
    if "TRK" in answer:
        [reason] = verify_answer(answer, None, VEHICLE, GOAL)
        assert reason.startswith("answer_has_substance: ")


@pytest.mark.parametrize(
    "answer",
    [
        "Everything looks fine and no action is needed.",
        "The truck is where it should be and the refund was sent.",  # restates the goal
        "1. Find the truck.\n2. Check the refund.\n3. Report back.",  # list numbers only
    ],
)
def test_domain_context_appears_used_fails_alone(answer):
    assert not domain_context_appears_used(answer, VEHICLE, GOAL)
    [reason] = verify_answer(answer, None, VEHICLE, GOAL)
    assert reason.startswith("domain_context_appears_used: ") and "vehicle" in reason


@pytest.mark.parametrize(
    "answer",
    ["The truck is at the Pune depot.", "Its rear brakes are worn and need attention."],
)
def test_paraphrased_context_counts_as_used(answer):
    results = {"vehicle": {**VEHICLE["vehicle"], "alerts": ["rear brake wear above threshold"]}}
    assert domain_context_appears_used(answer, results, GOAL)


def test_repeating_context_terms_from_the_goal_does_not_count():
    goal = "Is the truck at the Pune depot?"
    answer = "I cannot tell whether the truck is at the Pune depot."
    assert not domain_context_appears_used(answer, VEHICLE, goal)


def test_ignored_domain_is_named():
    [reason] = verify_answer(GOOD_ANSWER, None, {**VEHICLE, **PAYMENTS}, GOAL)
    assert "payments" in reason and "vehicle" not in reason


def test_number_formatting_does_not_matter():
    assert domain_context_appears_used("The next service is due in 1,250 km.", VEHICLE, GOAL)


@pytest.mark.parametrize("results", [{}, {"vehicle": {}}, {"vehicle": {"ok": True, "state": "fine"}}])
def test_nothing_distinctive_to_use_is_not_a_failure(results):
    assert domain_context_appears_used("The platform looks healthy today.", results, GOAL)


@pytest.mark.parametrize("retries", [0, 1, 3, 8])
def test_retry_loop_stops_when_the_model_never_answers(monkeypatch, dead_model, ask, retries):
    """8 retries is past LangGraph's default step limit of 25."""
    monkeypatch.setattr(graph, "MAX_VERIFIER_RETRIES", retries)
    attempts = 0
    real_prompt = graph.build_system_prompt

    def counting_prompt(state):
        nonlocal attempts
        attempts += 1
        return real_prompt(state)

    monkeypatch.setattr(graph, "build_system_prompt", counting_prompt)

    state = ask("Where is the truck?")

    print(f"\nMAX_VERIFIER_RETRIES={retries}: {attempts} model calls, then stopped")
    assert attempts == retries + 1
    assert state["retry_count"] == retries
    assert state["answer"] is None and not state["verifier_passed"]
    assert "ConnectError" in state["model_error"]
    assert "ConnectError" in state["verifier_reasons"][0]
