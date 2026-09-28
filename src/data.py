"""Dataset loading, shared by every stage.

lru_cache(maxsize=1) means the dataset is loaded once per process; any later
call returns the same object instantly. Hugging Face also caches the download
on disk (~/.cache/huggingface), so only the very first run hits the network.
"""
from functools import lru_cache

from datasets import load_dataset

from config import DATASET, CORPUS_CONFIG, QA_CONFIG


@lru_cache(maxsize=1)
def load_corpus():
    """40,181 rows of {passage: str, id: int}."""
    return load_dataset(DATASET, CORPUS_CONFIG)["test"]


@lru_cache(maxsize=1)
def load_qa():
    """707 rows of {question, answer, id, relevant_passage_ids: list[int]}."""
    return load_dataset(DATASET, QA_CONFIG)["test"]


@lru_cache(maxsize=1)
def passages_and_ids():
    """Whole columns as plain Python lists. Row i of one matches row i of the other.

    Reading a column once is far faster than corpus[i]["passage"] in a loop.
    """
    corpus = load_corpus()
    return corpus["passage"], corpus["id"]


@lru_cache(maxsize=1)
def id_to_passage():
    """passage id -> passage text, for O(1) lookups (the Stage 0 idea)."""
    passages, ids = passages_and_ids()
    return dict(zip(ids, passages))
