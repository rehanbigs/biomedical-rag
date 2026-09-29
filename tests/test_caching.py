import numpy as np

import llm
from semantic_cache import SemanticCache, normalise


class FakeEmbedder:
    """Maps known strings to fixed unit vectors so similarity is controlled."""
    def __init__(self, table): self.table = table
    def encode_query(self, text):
        v = np.array(self.table[text], dtype=np.float32)
        return v / np.linalg.norm(v)


def test_normalise():
    assert normalise("  What is BRCA1?  ") == normalise("what is   brca1")


def test_exact_and_semantic_hits_and_namespace_isolation():
    emb = FakeEmbedder({"Which bacteria caused plague?": [1, 0], "What bacterium causes the plague?": [0.98, 0.2],
                        "Recommend a movie": [0, 1]})
    cache = SemanticCache(emb, threshold=0.95)
    cache.put("Which bacteria caused plague?", {"answer": "Yersinia pestis"}, "hybrid:5")
    assert cache.get("which bacteria caused plague", "hybrid:5")[1] == "exact"
    value, how = cache.get("What bacterium causes the plague?", "hybrid:5")
    assert value["answer"] == "Yersinia pestis" and how.startswith("semantic")
    assert cache.get("What bacterium causes the plague?", "dense:5") is None      # other namespace
    assert cache.get("Recommend a movie", "hybrid:5") is None


def test_key_terms_block_brca1_vs_brca2_false_hit():
    # Nearly identical vectors (cosine ~0.99), like the real 0.907 case, but different gene names.
    emb = FakeEmbedder({"function of BRCA1?": [1, 0.1], "function of BRCA2?": [1, 0.12]})
    terms = lambda q: frozenset(t for t in q.lower().replace("?", "").split() if any(c.isdigit() for c in t))
    cache = SemanticCache(emb, key_terms_fn=terms, threshold=0.9)
    cache.put("function of BRCA1?", {"answer": "DNA repair"})
    assert cache.get("function of BRCA2?") is None


def test_llm_response_cache_avoids_second_api_call(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "_CACHE", llm._ResponseCache(tmp_path / "c.sqlite"))
    calls = []

    class FakeCompletions:
        def create(self, **params):
            calls.append(params)
            usage = type("U", (), {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})()
            msg = type("M", (), {"content": "Yersinia pestis [1]"})()
            return type("R", (), {"choices": [type("C", (), {"message": msg})()], "usage": usage})()

    client = llm.LLMClient(model="fake-model")
    client._client = type("O", (), {"chat": type("Ch", (), {"completions": FakeCompletions()})()})()
    msgs = [{"role": "user", "content": "plague?"}]
    first = client.chat(msgs, temperature=0)
    second = client.chat(msgs, temperature=0)
    assert len(calls) == 1 and not first.cached and second.cached and second.text == first.text
    client.chat(msgs, temperature=0.7)                 # non-zero temperature is never cached
    client.chat(msgs, temperature=0.7)
    assert len(calls) == 3


def test_rate_limiter_paces_instead_of_failing(monkeypatch):
    lim = llm._TokenRateLimiter(tokens_per_minute=100)
    slept = []
    clock = [1000.0]
    monkeypatch.setattr(llm.time, "time", lambda: clock[0])
    def fake_sleep(s):
        slept.append(s); clock[0] += s
    monkeypatch.setattr(llm.time, "sleep", fake_sleep)
    lim.wait("m", 80)
    lim.wait("m", 80)                                  # would exceed 100/min: must wait ~60 s
    assert slept and 59 < slept[0] < 62
