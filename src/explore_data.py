"""STAGE 0 EXERCISE - you write this one.

Goal: prove to yourself you can load the dataset and that you understand
the shape of the problem before you build anything.

Run it with:
    conda activate langchain-rag
    python src/explore_data.py

What you should see when it works: one biomedical question, its reference
answer, and the full text of the passages a human marked as relevant.
Read those passages properly. Finding them is the entire job of Stages 2-4;
answering from them is Stage 5.

------------------------------------------------------------------
TODO 1: load the two splits.

    from datasets import load_dataset
    corpus = load_dataset(DATASET, CORPUS_CONFIG)["test"]
    qa     = load_dataset(DATASET, QA_CONFIG)["test"]

TODO 2: print len(corpus) and len(qa), and print corpus[0] and qa[0].
        Look at the KEY NAMES in what prints. You need them for TODO 3.

TODO 3: pick one question (say qa[0]) and print:
          - the question text
          - the reference answer
          - for each id in its relevant_passage_ids, the matching passage TEXT

        The catch: relevant_passage_ids gives you IDs, but corpus[i] is
        indexed by ROW NUMBER, not by id. Scanning all 40k rows for every
        lookup is slow. Build a dict once:

            id_to_row = {pid: i for i, pid in enumerate(corpus["id"])}

        That dict idea comes back in Stage 6, so get comfortable with it.

TODO 4 (answer these in your head before moving on):
          - How long is a typical passage? Would it fit in a prompt?
          - How many passages are marked relevant per question?
          - Are any relevant_passage_ids MISSING from the corpus?
            (hint: compare the two sets. This bites you in Stage 6
             if you don't know about it now.)
------------------------------------------------------------------
"""

from config import DATASET, CORPUS_CONFIG, QA_CONFIG


def main():
    raise NotImplementedError("Stage 0: write this yourself - see the TODOs above")


if __name__ == "__main__":
    main()
