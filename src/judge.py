"""Stage 7a: a hand-rolled LLM-as-judge. Same method as Ragas, every step visible.

Three scores per answer:

FAITHFULNESS (is every claim backed by the passages the model was given?)
    Step 1  decompose the answer into atomic claims
            "BRCA1 repairs DNA and is linked to breast cancer"
            -> ["BRCA1 repairs DNA", "BRCA1 is linked to breast cancer"]
    Step 2  for each claim, ask: is it supported by the passages? (yes/no)
    score   = supported claims / total claims
    Why decompose first: judging a whole paragraph at once lets one true
    sentence "carry" a false one. Atomic claims make the judge commit claim
    by claim.

ANSWER RELEVANCY (does the answer address the question that was asked?)
    The judge writes 3 questions that the answer would be a good answer to.
    We embed them and the original question; score = mean cosine similarity.
    An evasive or off-topic answer generates questions unlike the original.
    This is Ragas's method: it needs no reference answer.

CORRECTNESS (does it agree with the human reference answer?)
    The judge compares the answer to BioASQ's reference: correct = 1,
    partially correct = 0.5, incorrect = 0. Faithfulness can be perfect while
    correctness is low, when retrieval found the wrong passages and the model
    faithfully summarised them.

Known judge biases (an interview favourite)
    * Leniency: LLM judges over-accept vague claims. We ask for strict yes/no
      per claim instead of a 1-10 score.
    * Length bias: longer answers look more thorough. Our answers are capped
      at 4 sentences.
    * Self-preference: models rate their own writing higher. The judge
      (gpt-oss-20b) is a different family from the generator (Qwen).
    * The judge is still an LLM. Validate it: hand-check a sample of verdicts
      (the CSV includes every verdict so you can).

Cost control: two judge calls per answer. Call 1 (claims + questions) sends
only the question and answer, so it's cheap. Call 2 (verify + correctness) is
the only one that carries the passages.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np

from config import JUDGE_MODEL

EXTRACT_PROMPT = """You evaluate answers from a biomedical question-answering system.

Question: {question}
Answer: {answer}

Do two things:
1. Split the answer into atomic factual claims: short, self-contained statements, one fact each. Ignore citation markers like [123]. Ignore disclaimers.
2. Write 3 different questions that this answer would be a complete, direct answer to.

Return JSON only: {{"claims": ["..."], "questions": ["...", "...", "..."]}}"""

VERIFY_PROMPT = """You are a strict fact-checker for a biomedical question-answering system.

Passages (the ONLY evidence you may use):
{passages}

Claims to check:
{claims}

Reference answer written by a human expert:
{reference}

Question: {question}
System answer: {answer}

Tasks:
1. For EACH claim, decide whether the passages explicitly support it. Background knowledge does NOT count. If a claim is only partly supported, mark it false.
2. Judge whether the system answer agrees with the reference answer: "correct" (same key facts/conclusion), "partial" (some key facts right, some missing or wrong), or "incorrect".

Return JSON only:
{{"verdicts": [{{"claim": "...", "supported": true, "passage_id": "123 or null"}}], "correctness": "correct|partial|incorrect", "reason": "one sentence"}}"""

CORRECTNESS_SCORE = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}


@dataclass
class JudgeResult:
    faithfulness: float | None
    answer_relevancy: float | None
    correctness: float | None
    claims: list = field(default_factory=list)
    verdicts: list = field(default_factory=list)
    correctness_reason: str = ""
    error: str | None = None


def parse_json(text: str) -> dict:
    """LLMs sometimes wrap JSON in prose or ```fences```. Take the outermost {...}."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


class Judge:
    def __init__(self, embedder, client=None):
        from llm import LLMClient
        self.embedder = embedder
        self.client = client or LLMClient(model=JUDGE_MODEL)
        # gpt-oss is a reasoning model: "low" effort keeps hidden reasoning
        # tokens (which we pay for) small. JSON mode forces parseable output.
        self.opts = {"response_format": {"type": "json_object"},
                     "extra_body": {"reasoning_effort": "low"}}

    def _ask(self, prompt: str, max_tokens: int) -> dict:
        resp = self.client.chat([{"role": "user", "content": prompt}], temperature=0,
                                max_tokens=max_tokens, **self.opts)
        return parse_json(resp.text)

    def evaluate(self, question: str, answer: str, passages: list[tuple[int, str]], reference: str) -> JudgeResult:
        try:
            first = self._ask(EXTRACT_PROMPT.format(question=question, answer=answer), max_tokens=1200)
            claims = [c for c in first.get("claims", []) if isinstance(c, str) and c.strip()]
            gen_qs = [q for q in first.get("questions", []) if isinstance(q, str) and q.strip()]

            relevancy = None
            if gen_qs:
                vecs = self.embedder.encode([question] + gen_qs)      # unit vectors: dot = cosine
                relevancy = float(np.mean(vecs[1:] @ vecs[0]))

            if not claims:
                return JudgeResult(None, relevancy, None, error="no claims extracted")

            passage_block = "\n\n".join(f'<passage id="{pid}">\n{" ".join(text.split()[:300])}\n</passage>'
                                        for pid, text in passages)
            claim_block = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
            second = self._ask(VERIFY_PROMPT.format(passages=passage_block, claims=claim_block, reference=reference,
                                                    question=question, answer=answer), max_tokens=2000)
            verdicts = second.get("verdicts", [])
            supported = sum(1 for v in verdicts if v.get("supported") is True)
            # Divide by the number of claims WE extracted, not the number of verdicts
            # returned: a judge that silently skips a claim mustn't inflate the score.
            faith = supported / len(claims)
            corr = CORRECTNESS_SCORE.get(str(second.get("correctness", "")).lower().strip())
            return JudgeResult(faith, relevancy, corr, claims, verdicts, second.get("reason", ""))
        except Exception as e:      # malformed JSON after retries, provider error...
            return JudgeResult(None, None, None, error=f"{type(e).__name__}: {e}"[:300])
