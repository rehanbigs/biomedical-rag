"""Stage 1: ask the LLM biomedical questions with NO retrieved context.

Run:  python src/baseline_no_context.py      -> notes/no_context_baseline.md

Why this exists
---------------
An LLM is a next-token predictor trained on a snapshot of the internet. It
"knows" facts only as statistical patterns in its weights, so on niche or
recent biomedical questions it can be fluent, confident and wrong
(hallucination). Nothing in next-token training rewards saying "I don't know".

This file records what the model says from memory alone. Stage 5 asks the
same questions WITH retrieved passages (rag.py --before-after). The
difference is the whole argument for RAG: facts placed in the context window
beat facts half-remembered from training.

The calls go through llm.LLMClient, so they're cached: rerunning this file,
or rag.py --before-after (which reuses these answers), costs nothing.
"""
from config import NOTES_DIR

# Fixed question ids (not random) so the before/after comparison is
# reproducible. Niche drugs and proteins (where memory is weakest), plus a
# list question and a yes/no question.
BASELINE_QUESTION_IDS = [4213, 3392, 4054, 1860, 1655]

SYSTEM = "You are a biomedical expert. Answer the question concisely in at most 3 sentences."


def ask_without_context(question: str) -> str:
    from llm import LLMClient
    return LLMClient().chat(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
        temperature=0, max_tokens=250,
    ).text


def main():
    from data import load_qa
    from llm import usage_report

    qa = {row["id"]: row for row in load_qa()}
    lines = ["# No-context baseline (Stage 1)", "",
             "The LLM answers from memory only, with no retrieved passages, at temperature 0.", ""]
    for qid in BASELINE_QUESTION_IDS:
        row = qa[qid]
        answer = ask_without_context(row["question"])
        lines += [f"## {row['question']}", "", f"**Reference:** {row['answer']}", "",
                  f"**Model (no context):** {answer}", "", "**Verdict:** _fill in: correct / vague / wrong_", ""]
        print(f"Q: {row['question']}\nREF: {row['answer'][:200]}\nLLM: {answer[:300]}\n")
    path = NOTES_DIR / "no_context_baseline.md"
    path.write_text("\n".join(lines))
    print(f"wrote {path}\n{usage_report()}")


if __name__ == "__main__":
    main()
