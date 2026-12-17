import pytest

from agent.router import DOMAINS, route_domains
from agent.subagents.clients import DOMAIN_CLIENTS


def test_every_domain_has_a_client():
    assert set(DOMAINS) == set(DOMAIN_CLIENTS)


@pytest.mark.parametrize(
    "goal, expected",
    [
        ("Where is truck 12 right now?", ["vehicle"]),
        ("Which lorries are low on fuel?", ["vehicle"]),
        ("Is anyone's odometer past 80,000 km?", ["vehicle"]),
        ("Why was this customer double charged?", ["payments"]),
        ("They want their money back", ["payments"]),
        ("The customer was debited twice", ["payments"]),
        ("List unpaid invoices from March", ["payments"]),
        ("Why is the nightly script throwing a traceback?", ["code"]),
        ("Review this PR before we merge", ["code"]),
        ("Why does the login function crash?", ["code"]),
        ("The build is failing since yesterday", ["code"]),
        ("Is any replica serving stale reads?", ["distributed_context"]),
        ("What do we know from the earlier session history?", ["distributed_context"]),
    ],
)
def test_single_domain(goal, expected):
    assert route_domains(goal) == expected


@pytest.mark.parametrize(
    "goal, expected",
    [
        ("Did the driver of van 7 pay the fuel bill?", ["vehicle", "payments"]),
        ("Find the bug in the refund service", ["payments", "code"]),
        (
            "Fleet payment code is out of sync across the cluster",
            ["vehicle", "payments", "code", "distributed_context"],
        ),
    ],
)
def test_multiple_domains(goal, expected):
    assert route_domains(goal) == expected


@pytest.mark.parametrize(
    "goal",
    [
        "",
        "   ",
        "Summarize current GPU utilization and recommend an action.",
        "What is the weather in Pune?",
    ],
)
def test_no_domain(goal):
    assert route_domains(goal) == []


@pytest.mark.parametrize(
    "goal",
    [
        "Which NVIDIA driver version is installed?",
        "How fast is the inference engine?",
        "Is the graphics card overheating?",
        "What is the postal code for Pune?",
        "Decode the payload and discard the carbon copy",
        "The file transfer is slow",
    ],
)
def test_lookalike_terms_do_not_route(goal):
    assert route_domains(goal) == []


def test_match_ignores_case():
    assert route_domains("REFUND STATUS?") == ["payments"]


@pytest.mark.parametrize(
    "goal",
    [
        "Which rigs are overdue for a service?",  # slang for trucks
        "Where is my vehcile?",  # typo
        "How far did unit 9 travel yesterday?",  # no vehicle term
        "Why does login hang since the last release?",  # no code term
    ],
)
def test_known_gaps(goal):
    """
    Phrasings the router misses today. Kept as a test so the gap is on record,
    and so that closing one shows up as a failure here.
    """
    assert route_domains(goal) == []
