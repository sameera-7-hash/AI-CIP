"""
Decides which domain sub-agents a goal should be sent to.

This is pattern matching, not a model call: it costs microseconds, gives the
same answer every time, and a wrong route can be traced to a specific term.
The trade-off is recall. A goal phrased with none of the known terms routes
to no domain, and the agent then answers from platform context alone.

Routing leans towards including a domain. An extra domain costs one parallel
call; a missed one costs the answer.
"""

from __future__ import annotations

import re

# Phrases that contain a domain term but mean something else. They are blanked
# out before matching, so "GPU driver" does not reach the vehicle agent.
_MISLEADING_PHRASES = re.compile(
    r"""\b(?:
        (?:gpu|nvidia|cuda|graphics|display|device|kernel)\s+drivers?
      | (?:inference|search|rules?|database|storage|rendering)\s+engines?
      | (?:message|event|data|system|memory|service)\s+bus(?:es)?
      | (?:graphics|video|gpu|sd|network)\s+cards?
      | (?:gpu|system|server)\s+telemetry
      | (?:zip|postal|pin|area|country|status|error|exit|qr|promo|discount)\s+codes?
      | (?:database|db|sql)\s+transactions?
      | (?:file|data|network)\s+transfers?
      | git\s+checkout
    )\b""",
    re.IGNORECASE | re.VERBOSE,
)

_DOMAIN_TERMS: dict[str, tuple[str, ...]] = {
    "vehicle": (
        r"vehicles?", r"vehicular", r"fleets?", r"trucks?", r"trucking",
        r"lorry", r"lorries", r"vans?", r"cars?", r"bus(?:es)?",
        r"motor(?:bike|cycle)s?", r"scooters?", r"evs?", r"drivers?",
        r"engines?", r"gps", r"odometers?", r"mileage", r"fuel\w*",
        r"tyres?", r"tires?", r"brak(?:e|es|ing)", r"telematics",
        r"telemetry", r"dash-?cams?", r"obd(?:-?ii)?", r"parked",
        r"automobiles?", r"ambulances?", r"taxis?", r"cabs?", r"speeding",
        r"oil change", r"(?:number|licen[cs]e) plates?",
    ),
    "payments": (
        r"pay", r"pays", r"paying", r"paid", r"unpaid", r"payments?",
        r"payable", r"payouts?", r"invoic(?:e|es|ed|ing)", r"refund\w*",
        r"charge-?backs?", r"(?:over|double[ -])?charged", r"transactions?",
        r"billing", r"bill(?:s|ed)?", r"checkout", r"cards?", r"wallets?",
        r"fraud\w*", r"merchants?", r"settlements?", r"upi", r"ledgers?",
        r"reconcil\w*", r"money", r"purchas(?:e|es|ed)", r"subscriptions?",
        r"debit\w*", r"deduct\w*", r"credited", r"transfers?", r"transferred",
        r"revenue", r"salar(?:y|ies)", r"payroll",
    ),
    "code": (
        r"codes?", r"codebases?", r"coding", r"repos?", r"repositor(?:y|ies)",
        r"pull requests?", r"merge (?:requests?|conflicts?)", r"prs?",
        r"commits?", r"bugs?", r"buggy", r"debug\w*", r"refactor\w*",
        r"stack ?traces?", r"tracebacks?", r"exceptions?", r"compil\w+",
        r"unit tests?", r"failing (?:tests?|builds?)", r"ci(?:/cd)?",
        r"(?:tests?|builds?) (?:is |are |was |were |keeps? )?(?:fail|broke)\w*",
        r"functions?", r"endpoints?", r"apis?", r"null pointers?", r"parsers?",
        r"regex\w*", r"syntax errors?", r"lint\w*", r"scripts?", r"git",
        r"github", r"gitlab", r"python", r"javascript", r"typescript",
        r"java", r"golang", r"rust",
    ),
    "distributed_context": (
        r"distributed", r"shared (?:context|state|memory)",
        r"context (?:store|graph|layer|service|sync\w*|propagation|sharing)",
        r"knowledge graphs?", r"session (?:state|history|context)",
        r"conversation history", r"replica\w*", r"consensus", r"same state",
        r"(?:previous|earlier|past|prior|last) (?:conversation|session|chat)s?",
        r"(?:other|all|both) (?:the )?agents?",
        r"shard(?:s|ed|ing)?", r"clusters?", r"nodes?(?!\.js)",
        r"(?:out of )?sync", r"synchroni[sz]\w*", r"stale",
        r"(?:in)?consisten(?:t|cy)", r"cross-agent",
        r"(?:across|between) (?:the |all )?(?:agents|services|regions)",
    ),
}

_DOMAIN_PATTERNS = {
    domain: re.compile(rf"\b(?:{'|'.join(terms)})\b", re.IGNORECASE)
    for domain, terms in _DOMAIN_TERMS.items()
}

DOMAINS: tuple[str, ...] = tuple(_DOMAIN_TERMS)


def route_domains(goal: str) -> list[str]:
    """Return every domain the goal touches, in DOMAINS order. May be empty."""
    text = _MISLEADING_PHRASES.sub(" ", goal)
    return [d for d, pattern in _DOMAIN_PATTERNS.items() if pattern.search(text)]
