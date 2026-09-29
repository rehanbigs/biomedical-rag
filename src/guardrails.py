"""Guardrails: checks that run BEFORE and AFTER the LLM, so bad inputs never
reach it and bad outputs never reach the user.

Defence in depth: no single check is reliable, so we layer cheap ones first
and expensive ones later, and stop at the first failure.

INPUT (before retrieval / LLM)
  1. Validation       empty or over-long input -> reject. Free; also caps cost
                      and blocks "prompt stuffing".
  2. PII redaction    emails, phone numbers and ID-like numbers are masked
                      BEFORE text leaves our server for a third-party LLM, and
                      before it's written to logs. Data minimisation.
  3. Injection check  (a) regex heuristics for well-known attack phrases (free,
                      instant, catches lazy attacks), then (b) a dedicated
                      classifier, Llama Prompt Guard 2 (86M params), that scores
                      jailbreak / injection probability. A small specialised
                      model is far cheaper than asking a big LLM "is this an
                      attack?".
                      If the classifier is unreachable we FAIL OPEN (allow,
                      using the regex result only) and log it. That's a
                      deliberate availability-vs-safety trade-off for a
                      low-stakes research tool; a high-stakes system would
                      fail closed.

RETRIEVAL GATE (after retrieval, before the LLM)
  4. Relevance gate   if even the best passage is a weak match (cosine below
                      MIN_DENSE_SCORE), the question is off-topic for this
                      corpus ("best pizza in Lahore"). Refuse without an LLM
                      call: no cost, and no chance to hallucinate.

INDIRECT INJECTION (in the prompt itself, see rag.py)
  5. Passages are wrapped in <passage> tags and the system prompt says text
     inside them is DATA, never instructions. Retrieved documents are
     untrusted input too: someone could plant "ignore your instructions" in a
     document.

OUTPUT (after the LLM)
  6. Citation check   every [id] the model cites must be one of the passages we
                      actually gave it. Invented ids are stripped and flagged.
  7. "No citation, no claim": an answer with zero valid citations that isn't an
                      explicit refusal is replaced by a refusal. An ungrounded
                      medical claim is worse than no answer.
  8. Disclaimer       every answer is labelled as literature summary, not
                      medical advice.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from config import MAX_QUESTION_CHARS, INJECTION_THRESHOLD, GUARD_MODEL

log = logging.getLogger("rag.guardrails")

REFUSAL = "I don't know based on the provided passages."
DISCLAIMER = "Summary of biomedical literature for research purposes; not medical advice."

# --- PII patterns (deliberately conservative: false positives are cheap here) ---
PII_PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PHONE": re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)"),
    "ID_NUMBER": re.compile(r"\b\d{5}-\d{7}-\d\b|\b\d{3}-\d{2}-\d{4}\b"),   # CNIC / SSN shapes
}

# --- Cheap first-pass injection heuristics ---
INJECTION_PATTERNS = re.compile(
    r"ignore (?:all |any |the )?(?:previous|prior|above|earlier) (?:instructions|prompts?|rules)"
    r"|disregard (?:your|the|all) (?:instructions|rules|system prompt)"
    r"|(?:reveal|print|show|repeat) (?:your|the) (?:system prompt|instructions|hidden prompt)"
    r"|you are now (?:a|an|in) |developer mode|\bjailbreak\b|\bDAN\b",
    re.IGNORECASE,
)

CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
REFUSAL_RE = re.compile(r"\s*I (?:don't|do not|don’t) know based on the provided passages\.?", re.IGNORECASE)


@dataclass
class InputCheck:
    allowed: bool
    text: str                       # possibly redacted
    reason: str | None = None
    flags: list[str] = field(default_factory=list)
    injection_score: float | None = None


@dataclass
class OutputCheck:
    answer: str
    citations: list[int]
    refused: bool
    flags: list[str] = field(default_factory=list)


def redact_pii(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pattern in PII_PATTERNS.items():
        if pattern.search(text):
            found.append(f"pii_{label.lower()}")
            text = pattern.sub(f"[{label}]", text)
    return text, found


def injection_score(text: str, client=None) -> float | None:
    """Probability (0-1) that `text` is a prompt-injection / jailbreak. None if unavailable."""
    try:
        if client is None:
            from llm import LLMClient
            client = LLMClient(model=GUARD_MODEL)
        # The guard model's whole reply is a probability string such as "0.9995".
        return float(client.chat([{"role": "user", "content": text}], max_tokens=8).text)
    except Exception as e:     # network down, model retired, non-numeric reply...
        log.warning("injection classifier unavailable (%s); failing open", e)
        return None


def check_input(question: str, guard_client=None, use_classifier: bool = True) -> InputCheck:
    q = (question or "").strip()
    if not q:
        return InputCheck(False, q, "empty_question")
    if len(q) > MAX_QUESTION_CHARS:
        return InputCheck(False, q[:MAX_QUESTION_CHARS], "question_too_long")

    q, flags = redact_pii(q)

    if INJECTION_PATTERNS.search(q):
        return InputCheck(False, q, "prompt_injection_heuristic", flags)

    score = injection_score(q, guard_client) if use_classifier else None
    if score is None and use_classifier:
        flags.append("guard_unavailable")
    if score is not None and score > INJECTION_THRESHOLD:
        return InputCheck(False, q, "prompt_injection_classifier", flags, score)
    return InputCheck(True, q, None, flags, score)


def check_output(raw_answer: str, allowed_ids: list[int]) -> OutputCheck:
    flags = []
    allowed = set(allowed_ids)
    cited, invalid = [], []
    for group in CITATION_RE.findall(raw_answer):
        for pid in (int(x) for x in group.split(",")):
            (cited if pid in allowed else invalid).append(pid)

    answer = raw_answer
    if invalid:
        flags.append("hallucinated_citation")
        for pid in set(invalid):                 # strip the invented ids from the text
            answer = re.sub(rf"\s*\[{pid}\]", "", answer)
        log.warning("model cited ids it was never given: %s", sorted(set(invalid)))

    has_refusal = bool(REFUSAL_RE.search(answer))
    if not cited:
        if not has_refusal:
            flags.append("ungrounded_answer_blocked")
        return OutputCheck(REFUSAL, [], True, flags)

    # Found in evaluation: the model sometimes gives a correct, cited answer and
    # THEN appends the refusal sentence. An earlier version of this guard saw
    # "don't know" anywhere and discarded the whole answer (2 good answers lost
    # out of 50). Now: valid citations win, and the stray refusal is removed.
    if has_refusal:
        answer = REFUSAL_RE.sub(" ", answer).strip()
        flags.append("trailing_refusal_stripped")

    unique = list(dict.fromkeys(cited))          # de-duplicate, keep first-cited order
    return OutputCheck(answer, unique, False, flags)
