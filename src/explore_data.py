"""Stage 0: look at the data before building anything.

Run:
    conda activate fsdl-text-recognizer-2022
    python src/explore_data.py

What it shows:
  1. The size and shape of the two tables (corpus and QA).
  2. One question, its reference answer, and the passages a human marked
     as relevant. Finding those passages is the job of Stages 2-4;
     answering from them is Stage 5.
  3. Three numbers that drive later design decisions:
       - passage length       -> does a passage fit in a prompt? (Stage 5)
       - relevant per question -> what Recall@k can even mean (Stage 6)
       - missing ids          -> the trap that silently lowers your scores
"""

import statistics

from datasets import load_dataset

# config.py holds every constant in one place, so no file hard-codes the
# dataset name. If the dataset changes, you edit one line.
from config import DATASET, CORPUS_CONFIG, QA_CONFIG


def main():
    # ------------------------------------------------------------------
    # 1. Load. The dataset has two "configs" (two separate tables), and
    #    each config has splits. We use the "test" split everywhere: it
    #    is the official evaluation set. The first run downloads and
    #    caches the data under ~/.cache/huggingface; later runs are instant.
    # ------------------------------------------------------------------
    corpus = load_dataset(DATASET, CORPUS_CONFIG)["test"]   # columns: passage, id
    qa = load_dataset(DATASET, QA_CONFIG)["test"]           # columns: question, answer, id, relevant_passage_ids

    print(f"corpus: {len(corpus):,} passages")
    print(f"qa:     {len(qa):,} questions\n")
    print("corpus[0] =", {k: str(v)[:120] for k, v in corpus[0].items()})
    print("qa[0]     =", qa[0], "\n")

    # ------------------------------------------------------------------
    # 2. The id -> row lookup.
    #
    #    relevant_passage_ids holds passage IDs (e.g. 31776899), but
    #    corpus[i] takes a ROW NUMBER (0..40180). They are different
    #    things. To find passage 31776899 you could loop over all 40k
    #    rows comparing ids: O(n) per lookup, and you'll do thousands of
    #    lookups in Stage 6.
    #
    #    Instead, build a dict once (O(n)), then every lookup is O(1):
    #        id_to_row[31776899] -> 1234  -> corpus[1234]
    #
    #    corpus["id"] returns the whole column as a Python list, which is
    #    much faster than reading corpus[i]["id"] one row at a time.
    # ------------------------------------------------------------------
    id_to_row = {pid: row for row, pid in enumerate(corpus["id"])}

    # ------------------------------------------------------------------
    # 3. One worked example: the question, the answer, the evidence.
    # ------------------------------------------------------------------
    example = qa[0]
    print("=" * 70)
    print("QUESTION:", example["question"])
    print("ANSWER:  ", example["answer"])
    print("RELEVANT PASSAGE IDS:", example["relevant_passage_ids"])
    for pid in example["relevant_passage_ids"]:
        row = id_to_row.get(pid)          # .get returns None instead of crashing on a missing id
        if row is None:
            print(f"\n--- passage {pid}: NOT IN CORPUS ---")
        else:
            print(f"\n--- passage {pid} (row {row}) ---")
            print(corpus[row]["passage"])
    print("=" * 70, "\n")

    # ------------------------------------------------------------------
    # 4. The three numbers.
    # ------------------------------------------------------------------
    # 4a. Passage length in words. Rough rule: 1 word is about 1.3 tokens.
    #     5 passages x ~250 words is ~1,600 tokens: easily fits in Llama 3's
    #     context window. That is why Stage 5 can send whole passages
    #     without chunking them.
    lengths = [len(p.split()) for p in corpus["passage"]]
    print(f"passage length (words): median {statistics.median(lengths):.0f}, "
          f"mean {statistics.mean(lengths):.0f}, max {max(lengths)}")

    # 4b. Relevant passages per question. If a question has 10 relevant
    #     passages and we retrieve only 5, we can't get them all. Keep
    #     that in mind when reading Recall@5 in Stage 6.
    n_relevant = [len(ids) for ids in qa["relevant_passage_ids"]]
    print(f"relevant per question:  median {statistics.median(n_relevant):.0f}, "
          f"mean {statistics.mean(n_relevant):.1f}, max {max(n_relevant)}")

    # 4c. Missing ids. A set difference: ids the QA file references
    #     MINUS ids that actually exist in the corpus. A missing passage
    #     can never be retrieved, so it lowers recall no matter how good
    #     the retriever is. Stage 6 has to handle this explicitly.
    corpus_ids = set(corpus["id"])
    referenced = {pid for ids in qa["relevant_passage_ids"] for pid in ids}
    missing = referenced - corpus_ids
    print(f"referenced ids: {len(referenced):,}, missing from corpus: {len(missing):,} "
          f"({len(missing) / len(referenced):.1%})")

    # How many questions have NONE of their relevant passages in the
    # corpus? Those are unanswerable for any retriever.
    hopeless = sum(1 for ids in qa["relevant_passage_ids"]
                   if ids and not any(pid in corpus_ids for pid in ids))
    print(f"questions with zero findable relevant passages: {hopeless}")


if __name__ == "__main__":
    main()
