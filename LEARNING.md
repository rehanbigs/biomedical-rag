# Learning guide

The roadmap (`Biomedical RAG Project Study Roadmap.md`) tells you *what to
build*. This file tells you *what you need to already understand walking into
each stage*, and how we work together so that the code in this repo is yours.

## How we work

1. **You write every `.py` file in `src/`.** I create the file with a
   docstring full of TODOs, the imports you'll need, and the one or two
   non-obvious hints. The logic is yours.
2. **I will not hand you a finished implementation** unless you ask for it
   explicitly after trying. If you're stuck, tell me what you tried and what
   happened — a wrong attempt is far more useful to debug than a blank file.
3. **Before each stage** I give you the prerequisite concepts below, the video
   to watch, and a 3-question gate.
4. **You must pass the gate out loud** before the next stage. If you can't
   explain it without notes, you haven't learned it yet — and these are the
   exact questions interviewers ask.
5. **Commit at the end of every stage.** Nine commits that each say what
   landed tells a much better story on GitHub than one dump at the end.

## Stage gates

### Stage 0 — Setup
**Prerequisites:** basic Python (dicts, list comprehensions), git add/commit/push.
**Watch:** nothing. Just read the dataset card.
**Gate:**
- What does one row of the corpus look like, and one row of the QA set?
- Why do you need an `id -> row` dict instead of scanning the corpus?
- How many relevant passages does a typical question have?

### Stage 1 — How LLMs work
**Prerequisites:** none technical. Curiosity.
**Concepts to walk in knowing nothing about, and walk out owning:**
tokenisation, next-token prediction, context window, temperature,
hallucination, why in-context facts beat memorised ones.
**Watch first:** Karpathy, *Intro to Large Language Models* (~1 hr).
**Gate:**
- What is a token, and why isn't it a word?
- Why can an LLM be confidently wrong?
- Why does pasting the right passage into the prompt fix much of that?

### Stage 2 — Embeddings and semantic search
**Prerequisites:** vectors, dot product, and what "cosine of the angle between
two vectors" means. If that's rusty, fix it *before* the video — 20 minutes on
3Blue1Brown's *Essence of Linear Algebra* ch. 1 and 9 is enough.
**Concepts:** embedding, vector space, cosine similarity, L2 normalisation,
why a normalised dot product *is* cosine similarity, batch encoding.
**Watch first:** StatQuest, *Word Embedding and Word2Vec* (~16 min).
**Gate:**
- What is an embedding, in one sentence, to a non-technical person?
- Why normalise, and what does that let you replace cosine similarity with?
- Give one query where dense search would fail. (Hint: think gene names.)

### Stage 3 — FAISS
**Prerequisites:** Stage 2 working. NumPy array shapes and dtypes — FAISS is
strict about `float32`, and a shape mismatch is the #1 error here.
**Concepts:** index, exact vs approximate nearest neighbour, inner product vs
L2, memory cost of 40k x 384 floats, why you persist the index to disk.
**Watch/read first:** Pinecone, *What is a vector database?*
**Gate:**
- What does `IndexFlatIP` actually do when you call `.search()`?
- Why is it exact, and what breaks at 10 million passages?
- What do HNSW or IVF trade away for speed?

### Stage 4 — BM25 and hybrid retrieval
**Prerequisites:** Stage 3 working. Comfort with sorting and ranking in Python.
**Concepts:** term frequency, inverse document frequency, document length
normalisation, the `k1` and `b` knobs, rank vs score, score scale
incompatibility, Reciprocal Rank Fusion.
**Read first:** Elastic, *Practical BM25 Part 2*. Then the 2-page RRF paper.
**Gate:**
- Why does IDF exist — what goes wrong without it?
- Why can't you just add a BM25 score to a cosine score?
- How does RRF sidestep that, and what does `k=60` control?

### Stage 5 — RAG end to end
**Prerequisites:** Stages 2-4 working. Reading API docs. Env vars and secrets.
**Concepts:** prompt template, grounding, citation, refusal ("I don't know"),
temperature 0 and determinism, context window budget, *Lost in the Middle*.
**Watch first:** freeCodeCamp *Learn RAG From Scratch* — first hour only.
**Gate:**
- Trace a question through your own pipeline, naming each file it touches.
- Why temperature 0 here, when chatbots use higher?
- Why send 5 passages and not 20?

### Stage 6 — Evaluating retrieval
**Prerequisites:** Stage 4 working. Set operations. Mean of a list.
**Concepts:** ground truth, Recall@k, Mean Reciprocal Rank, why you evaluate
retrieval *separately* from generation, the ID-mismatch trap from Stage 0.
**Read first:** Pinecone, *Evaluation Measures in Information Retrieval*.
**Gate:**
- Recall@5 vs MRR — what does each one punish that the other forgives?
- Why evaluate retrieval on its own?
- Hybrid loses to dense. What are your next three experiments?

### Stage 7 — Evaluating answers
**Prerequisites:** Stage 5 working. Patience with flaky LLM output parsing.
**Concepts:** LLM-as-judge, faithfulness, answer relevancy, claim
decomposition, judge bias (leniency, length bias, self-preference), sampling.
**Read first:** Ragas paper, Section 2.
**Gate:**
- How does a judge score faithfulness, step by step?
- Name two ways your judge could be systematically wrong.
- Why 50 questions here but 707 in Stage 6?

### Stage 8 — LangChain
**Prerequisites:** Stages 2-5 working *and understood*. This stage is only
valuable because you'll recognise every component.
**Concepts:** Runnable / LCEL pipe syntax, retriever interface, vector store
abstraction, EnsembleRetriever, prompt templates, where the abstraction leaks.
**Read first:** the official *Build a RAG app* tutorial.
**Gate:**
- Map each of your files to its LangChain equivalent, from memory.
- What does LangChain hide that you'd want visible in production?
- When would you not use it?

### Stage 9 — Serving and shipping
**Prerequisites:** Stage 5 working. HTTP basics (what a POST body is), and
Docker images vs containers.
**Concepts:** request/response models, Pydantic validation, app startup cost
(load the index once, not per request), layer caching in a Dockerfile, keeping
large artifacts out of the image and out of git.
**Watch first:** TechWorld with Nana, *Docker for Beginners* — first hour.
**Gate:**
- Why load the FAISS index at startup rather than inside the handler?
- Why does `COPY requirements.txt` come before `COPY . .`?
- What would you add before putting this in front of real users?
