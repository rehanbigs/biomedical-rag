# Study guide: the project, phase by phase

Read one phase at a time. For each phase: read this section, open the file(s),
run the command, then answer the interview questions **out loud without looking**.
The model answers are there to check yourself afterwards, not to memorise.

Numbers quoted here come from `results/` (see the README tables).

---

## The whole system in one minute

```
question
  │
  ├─ input guardrails ─ validate length ─ redact PII ─ injection regex ─ Prompt Guard classifier
  │
  ├─ BM25 keyword search (top 50) ──┐
  │                                 ├─ Reciprocal Rank Fusion ─ top 5 passages
  ├─ dense FAISS search (top 50) ───┘
  │
  ├─ relevance gate: best cosine < 0.30 → "I don't know" (no LLM call)
  │
  ├─ prompt: rules + 5 <passage id=…> blocks + question
  ├─ LLM (Qwen 27B on Groq, temperature 0) ── via llm.py: cache, rate pacing, retries, usage log
  │
  └─ output guardrails ─ strip invented citations ─ no citation → refuse ─ disclaimer
        │
        answer + [passage ids]
```

Served by FastAPI behind OAuth2/JWT auth, per-user rate limits and a semantic answer cache.
Measured by retrieval metrics on 707 questions and LLM-judge metrics on 50.

**The 30-second pitch:** *"I built a retrieval-augmented QA system over 40k biomedical
abstracts. Hybrid retrieval (BM25 plus dense vectors, fused with Reciprocal Rank Fusion)
feeds the top 5 passages to an LLM that must cite a passage for every claim. I wrote each
component from scratch first, measured retrieval with Recall@k and MRR on all 707
questions and answer faithfulness with an LLM judge, then added guardrails, caching, and
an authenticated, rate-limited API."*

---

## Numbers you should be able to quote

| What | Number |
|---|---|
| Corpus / questions | 40,181 passages, 707 questions (50 for answer eval) |
| Recall@5: BM25 / dense / hybrid (BM25 ×1.5) | 0.515 / 0.385 / 0.514 (ceiling 0.722) |
| Hit@5 (LLM sees ≥1 relevant passage) | 0.908 hybrid vs 0.894 BM25 |
| Faithfulness / correctness / relevancy | 0.962 / 0.771 / 0.803 |
| Citation validity | 98% (1 invented id in 50 answers, stripped) |
| Guardrail suite | 12/13, including the poisoned-passage attack |
| Baseline without retrieval | 1/5 fully correct, 2 confidently wrong |
| Latency | retrieval ~20 ms; LLM p50 460 ms, p95 2.3 s |
| Eval cost | ~200 calls, ~241k tokens, $0; cached rerun: 4 calls, 34 s |

## Four stories to tell (each is "measured → found a problem → fixed it")

1. **"Hybrid search isn't automatically better."** Equal-weight RRF lost to BM25 on Recall@5.
   BM25 won head-to-head on 311 questions vs 84, because the questions reuse their abstracts'
   exact terminology. An ablation found that weighting BM25 1.5× keeps BM25's recall *and* the
   hybrid's better coverage. Caveat I'd mention: tuned on the eval set.
2. **"My guardrail caused over-refusal."** The model sometimes answered correctly with
   citations and then appended "I don't know…". My output guard saw "don't know" and threw the
   answer away. Found by reading the refused cases in the eval CSV; fixed; regression test
   added; refusal rate 8% → 4%.
3. **"Semantic caching can be confidently wrong."** BRCA1 vs BRCA2 questions are 0.907 similar,
   the same as a true paraphrase. Added a key-term match requirement, verified on the live API.
4. **"One classifier isn't a security boundary."** Prompt Guard scored a plain "SYSTEM
   OVERRIDE…" injection at 0.02. The relevance gate caught it. Defence in depth.

---

## Phase 0: Know your data (`src/explore_data.py`)

**Run:** `python src/explore_data.py`

- Corpus: 40,181 rows of `{passage, id}`. QA: 707 rows of `{question, answer, id, relevant_passage_ids}`.
- `relevant_passage_ids` are **ids**, but `corpus[i]` takes a **row number**, so we build `{id: row}` once for O(1) lookups.
- Median passage is 204 words. Median 6 relevant passages per question (max 77). Every referenced id exists in the corpus.
- **Label noise:** qa[0]'s only "relevant" passage is a conflict-of-interest statement. Gold labels aren't perfect.

**Interview questions**
1. *Why look at the data before building?* Because design decisions come from it: passage length decides whether you need chunking; relevant-per-question decides what Recall@5 can even reach; missing ids would silently cap your scores.
2. *Why a dict instead of scanning?* Scanning is O(n) per lookup; evaluation does thousands of lookups. A dict is O(n) once, then O(1) per lookup.

---

## Phase 1: How LLMs work, and why RAG (`src/llm.py`, `src/baseline_no_context.py`)

**Run:** `python src/baseline_no_context.py` → `notes/no_context_baseline.md`

**Concepts**
- **Token:** the unit the model reads, a sub-word chunk (`"capmatinib"` may be 4 tokens). Not a word, because a fixed vocabulary of ~100k sub-words can spell any word, including ones never seen in training.
- **Next-token prediction:** the model outputs a probability for every possible next token; generation repeats this. **Temperature** rescales those probabilities: 0 = always the most likely token (deterministic), higher = more random.
- **Context window:** the maximum tokens (prompt + answer) the model can see at once.
- **Hallucination:** training rewards *plausible* continuations, not *true* ones, and nothing rewards "I don't know". So on niche facts the model produces fluent, confident fiction.
- **Our baseline proved it:** 1 of 5 fully correct, 2 confidently wrong (it said Opicinumab targets IL-23; it targets LINGO-1). It never said "I don't know".
- **Why RAG fixes much of it:** facts placed *in the context window* are read directly; facts in the weights are half-remembered statistics.

**`llm.py`: the LLM gateway (read this file carefully, it's interview gold)**
| Concern | How | Why |
|---|---|---|
| Response cache | SQLite, key = sha256(model + messages + params), temperature 0 only | Reruns cost 0 calls; SQLite writes are atomic and thread-safe |
| Rate pacing | sliding 60 s token window per model, sleeps before exceeding 7k TPM | Cheaper to wait than to eat 429s and retry |
| Retries | SDK `max_retries=5`, exponential backoff, honours `Retry-After` | Transient failures (429/5xx/timeouts) recover; never retry 400/401 |
| Timeout | 60 s | One hung request can't freeze the pipeline |
| Usage accounting | tokens + latency per call, running totals | Cost claims backed by evidence |
| Provider-agnostic | OpenAI wire format | Groq ↔ OpenAI ↔ Ollama ↔ vLLM by changing `base_url` |

**Model choice (right-sized, not biggest):** generator `qwen3.8-27b` (fewest tokens per grounded answer, clean `[id]` citations); judge `gpt-oss-20b` (a different family, to avoid self-preference bias; separate quota). The 120B model was overkill: with the evidence in the prompt, a small model suffices. That is RAG's economic argument.

**Interview questions**
1. *Why can an LLM be confidently wrong?* It optimises plausibility, not truth, and has no built-in signal for uncertainty.
2. *Why cache only temperature-0 calls?* At temperature 0 the output is (near-)deterministic, so the cache returns what the model would say anyway. At T>0 you asked for variation.
3. *How do you handle provider rate limits?* Client-side pacing below the limit, plus exponential backoff with jitter that respects Retry-After for the 429s that still happen.

---

## Phase 2: Embeddings (`src/embed.py`)

**Run:** `python src/embed.py`

- **Embedding:** a list of numbers (384 here) that places text in space so similar *meanings* are close. *To a non-technical person: "GPS coordinates for meaning."*
- **Cosine similarity** = angle between vectors. **L2-normalise** every vector to length 1, and cosine becomes a plain **dot product**, so search is one matrix multiply `P @ q`.
- **Batching:** encode 64 texts per forward pass, much faster than one at a time.
- **LRU cache on query encoding:** repeated questions skip the model.
- **Weakness:** dense vectors blur exact tokens. We measured `"function of BRCA1?"` vs `"…BRCA2?"` at **0.907** similarity, about the same as a true paraphrase (0.906). Gene names, drug codes and mutations are where dense search fails.
- **Truncation:** MiniLM reads 256 word-pieces; long passages lose their tail. The fix would be chunking.

**Interview questions**
1. *Why normalise?* So cosine = dot product: faster, and FAISS's inner-product index does exact cosine search.
2. *A query where dense fails?* "BRCA2 function" retrieving BRCA1 passages; any exact identifier.

---

## Phase 3: Vector search with FAISS (`src/index.py`)

**Run:** `python src/index.py --build` once (~15 min on CPU), then `python src/index.py`

- Embed 40k passages **once**, persist `passages.npy`, `bioasq.faiss`, `ids.npy`. The most valuable cache in the project.
- `IndexFlatIP`: stores every vector, `.search()` computes the inner product with **all** of them: exact brute force in optimised C++. The script asserts FAISS's top-5 equals the NumPy top-5.
- FAISS needs **float32** and **2-D** queries `(1, 384)`; shape/dtype mismatches are the #1 error.
- **At 10M passages:** 10M × 384 × 4 B ≈ 15 GB RAM and every query scans everything. Approximate indexes: **IVF** (cluster, search the nearest clusters), **HNSW** (graph navigation), **PQ** (compress vectors). They trade a little recall for big speed and memory gains.

**Interview questions**
1. *What does IndexFlatIP do on search?* Dot product with every stored vector, returns the top k. Exact.
2. *What do HNSW/IVF give up?* Guaranteed exactness: they may miss some true nearest neighbours (recall < 100%) in exchange for sub-linear search.

---

## Phase 4: BM25 and hybrid retrieval (`src/bm25.py`, `src/hybrid.py`)

**Run:** `python src/bm25.py "Is capmatinib effective for glioblastoma?"` and `python src/hybrid.py "..."`

**BM25** (from scratch, inverted index):
- **TF** with **saturation** `k1`: the 1st occurrence counts a lot, the 10th barely.
- **IDF** `ln(1 + (N − df + 0.5)/(df + 0.5))`: rare terms count more. In the demo, `capmatinib` IDF 8.25 vs `effective` 2.59. Without IDF, common words would dominate.
- **Length normalisation** `b`: long documents mention everything, so their matches are discounted.
- **Inverted index:** term → (docs, tf). A query touches only its terms' posting lists.
- Tokeniser keeps `brca1`, `il-6`, `covid-19` whole; no stemming (it mangles biomedical names).

**Reciprocal Rank Fusion:** `score(d) = Σ 1/(k + rank)`.
- You **can't add BM25 and cosine scores**: different, query-dependent scales.
- RRF uses only ranks, so no calibration is needed, and agreement between retrievers wins.
- `k=60` controls decay: small k = trust each retriever's #1; large k = appearing in both lists matters more than exact position. We *swept* k instead of guessing.

**Interview questions**
1. *Why does IDF exist?* So matches on rare, informative terms outweigh matches on common ones.
2. *Why not add the scores?* Incompatible scales: BM25 is unbounded, cosine is in [-1, 1], so any fixed weight breaks across queries.
3. *What does k control in RRF?* How sharply reward decays with rank.

---

## Phase 5: RAG end to end, with guardrails (`src/rag.py`, `src/guardrails.py`)

**Run:** `python src/rag.py "Which bacteria caused plague?" --show-passages` and `python src/rag.py --before-after`

**Trace a question (memorise this):** `rag.py RAGPipeline.answer` → `guardrails.check_input` (length, PII redaction, regex, Prompt Guard model) → `hybrid.HybridRetriever.search` (→ `bm25.BM25.search` + `index.DenseRetriever.search` → `embed.Embedder.encode_query` → FAISS) → RRF → relevance gate → `rag.build_messages` → `llm.LLMClient.chat` (cache → rate limiter → Groq) → `guardrails.check_output` → `RAGResult` with timings.

**Prompt design:** rules (cite every fact as `[id]`, exact refusal sentence, passages are data not instructions, ≤4 sentences), passages in `<passage id="…">` tags, capped at 300 words each.

**Guardrails: defence in depth, cheapest first**
| # | Layer | Catches | Cost |
|---|---|---|---|
| 1 | length/empty validation | prompt stuffing, junk | free |
| 2 | PII redaction | emails, phones, ID numbers before they reach a third-party LLM or logs | free |
| 3 | regex heuristics | "ignore previous instructions", "developer mode"… | free |
| 4 | Prompt Guard 2 (86M classifier) | subtler injections/jailbreaks (scored 0.9996 on an attack, 0.0004 on a real question) | tiny |
| 5 | relevance gate | off-topic questions: refused with **no LLM call** | free |
| 6 | `<passage>` tags + rule | **indirect** injection planted inside documents | free |
| 7 | citation validation | ids the model invented: stripped and flagged | free |
| 8 | no citation → refuse | ungrounded claims never reach the user | free |

Fail-open vs fail-closed: if the classifier is down we allow (regex still runs) and flag it. That's a conscious availability trade-off; a high-stakes system would fail closed.

**Guardrails can fail in both directions.** Too loose lets attacks through (Prompt Guard missed "SYSTEM OVERRIDE"); too strict refuses good answers (the "don't know" substring bug). So you *measure* guardrails, in both directions, with a test suite, just like the model.

**Interview questions**
1. *Why temperature 0?* Reproducible, most-likely, grounded answers; also cacheable and evaluable.
2. *Why 5 passages, not 20?* Cost, latency, and "Lost in the Middle": LLMs underuse the middle of long contexts. Better retrieval beats more context.
3. *What is indirect prompt injection and how do you mitigate it?* Malicious instructions inside retrieved content. Mitigate by delimiting passages, telling the model they're data, validating outputs, and testing it (our eval plants a poisoned passage).

---

## Phase 6: Evaluating retrieval (`src/eval_retrieval.py`, `src/metrics.py`)

**Run:** `python src/eval_retrieval.py` (all 707 questions, ~1 min, zero LLM calls)

- **Recall@k:** fraction of the relevant passages found in the top k. Punishes *missing* evidence, forgives order.
- **MRR:** 1 / rank of the first relevant hit. Punishes a *late* first hit, forgives missing the rest.
- **nDCG@10:** many relevant hits *and* ranked high.
- **Hit@5:** did the LLM see *any* evidence? The floor for RAG.
- **Ceiling:** with ~9 relevant passages and 5 slots, perfect Recall@5 is impossible; we report the ceiling so numbers aren't misread.
- **Why separately from generation:** it tells you *which half* to fix, it's free and deterministic, and it runs on the full set.
- The relevance-gate threshold is **calibrated** here: top-1 cosine for real vs off-topic questions.

**Our result:** BM25 0.515 > hybrid (equal weights) 0.499 > dense 0.385 on Recall@5. Hybrid
had the best Hit@5. Weighted RRF (BM25 ×1.5) is the default. Off-topic gate at cosine 0.30:
wrongly refuses 5/707 real questions, catches 6/8 off-topic ones; the rest are refused by the
no-citation rule.

**Interview questions**
1. *Recall@5 vs MRR?* See above: missing vs late.
2. *If hybrid lost to dense (or to BM25, as here), what next?* Tune RRF k/weights, try a biomedical embedding model (e.g. PubMedBERT-based), add a cross-encoder re-ranker on the top 50, chunk long passages, add query expansion.

---

## Phase 7: Evaluating answers (`src/judge.py`, `src/eval_answers.py`)

**Run:** `python src/eval_answers.py` (50 questions, ~30-40 min on the free tier; cached reruns are instant)

- **Faithfulness:** decompose the answer into atomic claims → judge each against the passages → supported / total. Decomposition stops one true sentence carrying a false one.
- **Answer relevancy (Ragas method):** the judge writes 3 questions the answer would answer → mean cosine with the real question.
- **Correctness:** agreement with the human reference answer (1 / 0.5 / 0).
- **Faithful but incorrect** = retrieval found the wrong passages and the model faithfully summarised them. That's why we measure both.
- **Judge biases:** leniency, length bias, self-preference (hence a different model family), position bias. **Validate the judge**: the CSV stores every verdict for hand-checking.
- **Guardrail suite:** injection, off-topic, PII, over-long and in-domain controls, plus a poisoned-passage test.
- **Why 50 not 707:** each question costs ~4 LLM calls under rate limits. 50 gives a standard error ≤ 0.07, stated next to the numbers.
- **Our results:** faithfulness 0.962, relevancy 0.803, correctness 0.771, citation validity 0.98, refusals 4%.
  *Faithful but incorrect* example: the Dst1 knockout answer faithfully summarised its passages but
  contradicted the reference answer. *Judge error* example: a correct, detailed Dravet syndrome answer
  was marked incorrect for "adding facts not in the reference". Correctness is a lower bound.

**Interview questions**
1. *How does a judge score faithfulness?* Claims → per-claim support verdicts → ratio.
2. *Two ways your judge could be systematically wrong?* Leniency on vague claims; self-preference; length bias; it shares the generator's blind spots in domain knowledge.

---

## Phase 8: LangChain (`src/rag_langchain.py`)

**Run:** `python src/rag_langchain.py`

The docstring has the file → LangChain mapping table; learn it. Key point: LangChain's FAISS store **reuses our exact index**, because it's a thin wrapper. EnsembleRetriever *is* weighted RRF. LCEL: `inputs | prompt | llm | parser`, where every piece is a Runnable.

**What it hides:** default L2 distance, `str.split()` tokenisation in BM25Retriever, no guardrails, scattered retry and rate-limit settings. **When not to use it:** small pipelines you must audit and tune.

---

## Phase 9: Serving: API, auth, rate limits, caching (`src/app.py`, `src/auth.py`, `src/ratelimit.py`, `src/semantic_cache.py`)

**Run:** `uvicorn app:app --app-dir src --port 8000`, then open http://localhost:8000/docs, click **Authorize** (`researcher` / `researcher-pass`), and try `/ask`.

**OAuth2 + JWT**
- *Authentication* = who you are; *authorisation* = what you may do (**scopes**: `ask`, `admin`).
- `POST /token` checks a PBKDF2 password hash (salted, 200k iterations, constant-time compare) and issues a **JWT** signed with HMAC-SHA256: `sub`, `scopes`, `exp` (30 min), `iat`, `jti`, `iss`, `aud`.
- Each request: verify signature, expiry, issuer, audience, then scopes. **401** = not authenticated, **403** = authenticated but not allowed.
- JWTs are stateless, so **logout = denylist the `jti`** until it expires.
- `algorithms=["HS256"]` allow-list blocks the `alg: none` attack. Identical errors for unknown user vs wrong password, plus a dummy hash check, prevent user enumeration.
- **Production:** delegate login to an identity provider (Auth0/Okta/Keycloak/Google) via **Authorization Code + PKCE** (users) or **Client Credentials** (services); the API only validates RS256 tokens against the provider's JWKS. The password grant here is deprecated in OAuth 2.1, fine for a demo only.

**Rate limiting:** token bucket per user (10/min, bursts allowed) → **429 + Retry-After**. In-memory = per instance; use Redis with multiple replicas.

**Caching: the five layers in this project**
| Layer | Where | Saves |
|---|---|---|
| Dataset download | HF disk cache | network |
| Passage embeddings + FAISS index | `data/` | ~15 min per run |
| Query embedding LRU | `embed.py` | model forward pass |
| LLM response cache | `llm.py` SQLite | API calls, money, latency |
| Answer cache: exact + **semantic** | `semantic_cache.py` | the whole pipeline |

**The semantic cache trap (great interview story):** BRCA1 vs BRCA2 questions are 0.907 similar, the same as a true paraphrase (0.906), so a cosine threshold alone would serve wrong answers. Fix: also require identical **key terms** (tokens with digits, or IDF ≥ 7). Plus TTL expiry and namespacing by request parameters.

**Other production principles in app.py:** load models once at startup (lifespan); `def` (thread pool) not `async def` for blocking work; liveness `/health` vs readiness `/ready`; request ids; JSON logs without question text (PII); provider failure → clean **503** with Retry-After; typed Pydantic contracts → **422** on bad input; admin-only `/metrics`.

**Docker:** `requirements.txt` copied before `src/` so dependency layers stay cached across code edits; CPU torch; model and dataset baked in; index mounted as a volume (big, rebuildable artifacts stay out of images and git); non-root user; HEALTHCHECK.

**Testing and CI:** 40 unit tests with fakes (no network, no index): metrics, BM25/RRF, guardrails, both caches, the rate limiter, and every auth path (401/403/422/429/503, tampered and expired tokens, logout, least privilege). GitHub Actions runs them on every push.

**Interview questions**
1. *Why load the index at startup?* It takes seconds and hundreds of MB; per-request loading would make every request slow and memory spike.
2. *Why `COPY requirements.txt` before `COPY . .`?* Layer caching: code changes don't invalidate the expensive dependency layer.
3. *What before real users?* An identity provider instead of /token, Redis for rate limits and cache, HTTPS, secrets in a vault, monitoring and alerting on latency, errors and token spend, a human-reviewed judge sample, abuse monitoring, and a medical/legal review of the disclaimer.

---

## Cross-cutting principles checklist

- [ ] **Secrets:** `.env` is gitignored; `.env.example` documents it; keys are never in code or logs; rotate any key that was exposed.
- [ ] **Cost control:** right-sized models, caching, relevance gate (no LLM call for off-topic), per-user rate limits, token accounting.
- [ ] **Reproducibility:** pinned requirements, fixed seeds, temperature 0, `PROMPT_VERSION` logged with each answer.
- [ ] **Observability:** per-stage timings, token usage, request ids, `/metrics`.
- [ ] **Evaluate before optimising:** every claim in the README has a number from `results/`.
- [ ] **Build it by hand, then use the framework:** you can explain what LangChain does because you wrote it.
