"""
Clients for the domain sub-agents owned by the other groups.

All four are placeholders: those systems do not exist yet, so each returns
canned data marked `"placeholder": True`. The marker travels into the prompt
and the API response so nobody mistakes the numbers for real ones.

To connect a real system, replace the function registered in DOMAIN_CLIENTS.
The contract is `async (goal: str) -> dict`:
  - raise on failure. The dispatcher records the error for that domain and
    carries on with the others.
  - do not block the event loop. Wrap blocking calls in `asyncio.to_thread`,
    otherwise the dispatcher's timeout cannot fire.
"""

from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable

DomainClient = Callable[[str], Awaitable[dict[str, Any]]]

_STUB_LATENCY_SECONDS = 0.05


async def vehicle_client(goal: str) -> dict[str, Any]:
    await asyncio.sleep(_STUB_LATENCY_SECONDS)
    return {
        "placeholder": True,
        "vehicle_id": "TRK-104",
        "location": "Pune depot",
        "fuel_pct": 37,
        "next_service_km": 1250,
        "alerts": ["rear brake wear above threshold"],
    }


async def payments_client(goal: str) -> dict[str, Any]:
    await asyncio.sleep(_STUB_LATENCY_SECONDS)
    return {
        "placeholder": True,
        "transaction_id": "TXN-88213",
        "amount_inr": 4599,
        "state": "refund pending",
        "risk_score": 0.18,
    }


async def code_client(goal: str) -> dict[str, Any]:
    await asyncio.sleep(_STUB_LATENCY_SECONDS)
    return {
        "placeholder": True,
        "repository": "checkout-service",
        "failing_test": "test_retry_backoff",
        "suspect_commit": "a41f9c2",
        "summary": "retry loop ignores the backoff ceiling",
    }


async def distributed_context_client(goal: str) -> dict[str, Any]:
    await asyncio.sleep(_STUB_LATENCY_SECONDS)
    return {
        "placeholder": True,
        "session_id": "SES-5521",
        "replicas_in_sync": "2/3",
        "max_staleness_ms": 840,
        "summary": "replica mumbai-b is lagging behind the primary",
    }


# Keys must match agent.router.DOMAINS.
DOMAIN_CLIENTS: dict[str, DomainClient] = {
    "vehicle": vehicle_client,
    "payments": payments_client,
    "code": code_client,
    "distributed_context": distributed_context_client,
}
