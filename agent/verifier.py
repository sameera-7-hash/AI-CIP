"""
Readiness gate: checks an answer before it goes back to the caller.

Three checks, each usable on its own:
  generation_succeeded         the model returned something
  answer_has_substance         it is more than "OK" or a repeated word
  domain_context_appears_used  it draws on what the domain agents returned

These are string heuristics, not fact checking. The last one shows that the
answer repeats specifics from the context, not that it is right about them.
"""

from __future__ import annotations

import re
from typing import Any, Iterator, Optional

MIN_DISTINCT_WORDS = 4

# Function words long enough to pass the length filter in _distinctive_terms.
_COMMON_WORDS = frozenset(
    "about above after again against also because been before behind being below "
    "between both could does down during each even every from have here into just "
    "like made make many more most much must need none only other over same "
    "should some still such than that their them then there these they this those "
    "through under until upon very were what when where which while will with "
    "within without would your".split()
)


def generation_succeeded(answer: Optional[str], model_error: Optional[str]) -> bool:
    return model_error is None and bool(answer and answer.strip())


def answer_has_substance(answer: str) -> bool:
    return len(set(re.findall(r"\w+", answer.lower()))) >= MIN_DISTINCT_WORDS


def unused_domains(answer: str, domain_results: dict[str, dict], goal: str) -> list[str]:
    """
    Domains whose results left no trace in the answer.

    Terms already in the goal do not count, since an answer that only restates
    the question would contain them too. One matching figure or identifier is
    enough; ordinary words need two. A domain whose results hold too little to
    go on (no figures and at most one word) cannot be judged and is not reported.
    """
    goal_ids, goal_words = _distinctive_terms(goal)
    answer_ids, answer_words = _distinctive_terms(answer)

    unused = []
    for domain, result in domain_results.items():
        ids, words = _distinctive_terms(" ; ".join(_leaf_values(result)))
        ids -= goal_ids
        words -= goal_words
        if not ids and len(words) < 2:
            continue
        words_needed = 1 if len(words) < 2 else 2
        if not ids & answer_ids and len(words & answer_words) < words_needed:
            unused.append(domain)
    return unused


def domain_context_appears_used(
    answer: str, domain_results: dict[str, dict], goal: str = ""
) -> bool:
    return not unused_domains(answer, domain_results, goal)


def verify_answer(
    answer: Optional[str],
    model_error: Optional[str],
    domain_results: dict[str, dict],
    goal: str,
) -> list[str]:
    """Return why the answer was rejected. An empty list means it passed."""
    if not generation_succeeded(answer, model_error):
        return [f"generation_succeeded: {model_error or 'model returned an empty answer'}"]

    reasons = []
    if not answer_has_substance(answer):
        reasons.append("answer_has_substance: answer is too short or repetitive")
    unused = unused_domains(answer, domain_results, goal)
    if unused:
        reasons.append(
            "domain_context_appears_used: answer does not use the results from "
            + ", ".join(unused)
        )
    return reasons


def _leaf_values(value: Any) -> Iterator[str]:
    """Values only. Keys are field names the model may well never repeat."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaf_values(item)
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _leaf_values(item)
    elif value is not None and not isinstance(value, bool):
        yield str(value)


def _distinctive_terms(text: str) -> tuple[set[str], set[str]]:
    """Split text into (figures and identifiers, distinctive words)."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())  # 1,250 -> 1250
    tokens = re.findall(r"[^\W_]+(?:[-_./][^\W_]+)*", text)
    # Single digits are skipped: "1." in a numbered list is not evidence.
    ids = {t for t in tokens if len(t) > 1 and any(c.isdigit() for c in t)}
    words = set(re.findall(r"[^\W\d_]{4,}", text)) - _COMMON_WORDS
    # The first five letters stand in for a stem: "brakes" matches "brake".
    return ids, {w[:5] for w in words}
