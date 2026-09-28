# Biomedical RAG Project: Study Roadmap

Oct 27, 2026 · @rehan

## How to use this roadmap

Work through the stages in order, about 2 to 3 hours a day, and you will have the full BioASQ RAG project on GitHub in 10 to 12 days. Each stage gives you the idea first, then a short build exercise that becomes part of the final repo, so nothing you write is thrown away.

The rule throughout: build each piece from scratch in plain Python before using a library for it. You add LangChain only in Stage 8, once you can explain what it is doing for you. That is what lets you answer interview questions with confidence.

| Stage | Topic | Days | What you add to the repo |
| --- | --- | --- | --- |
| 0 | Setup | 0.5 | Environment, repo, dataset loaded, an LLM you can call |
| 1 | How LLMs work | 1 | Notes only |
| 2 | Embeddings and semantic search | 1 | `embed.py`: passages to vectors, cosine search |
| 3 | Vector search with FAISS | 0.5 | `index.py`: FAISS index over 40k passages |
| 4 | BM25 and hybrid retrieval | 1 | `bm25.py`, `hybrid.py` with Reciprocal Rank Fusion |
| 5 | RAG end to end | 1.5 | `rag.py`: retrieve, prompt with citations, generate |
| 6 | Evaluating retrieval | 1 | `eval_retrieval.py`: Recall@k and MRR table |
| 7 | Evaluating answers | 1 | `eval_answers.py`: Ragas faithfulness and relevancy |
| 8 | LangChain | 1 | `rag_langchain.py`: the same pipeline in LangChain |
| 9 | Serving and shipping | 1.5 | FastAPI app, Dockerfile, README with results |

Watch the videos at 1.25x and code along. Read the linked docs only for the parts the exercise needs. If a stage takes longer, cut Stage 8 rather than the evaluation stages: the evaluation numbers are what make the project stand out on your CV.

&#91;embedded content: the finished pipeline · which stage builds each part\]

The question goes to both searches, RRF merges their rankings, and Llama 3 answers from the top five passages. Stage 6 checks the retrieval half and Stage 7 checks the answers.

## Stage 0: Setup (half a day)

Goal: by tonight you can load the dataset, call an LLM from Python, and the repo is on GitHub.

1. Create a public GitHub repo called `biomedical-rag`, with a Python virtual environment and a `requirements.txt`.
2. Install the basics: `pip install datasets sentence-transformers faiss-cpu rank-bm25 numpy pandas`.
3. Get an LLM you can call for free. Pick one:
   - [Ollama](https://ollama.com): runs Llama 3 on your own machine (`ollama pull llama3.2:3b`). Free, offline, slower on CPU.
   - [Groq](https://console.groq.com): free API key, very fast hosted Llama 3. Easier if your laptop is slow.
4. Load the dataset and look at it before doing anything else:

```python
from datasets import load_dataset

corpus = load_dataset("enelpol/rag-mini-bioasq", "text-corpus")["test"]               # 40,181 rows: passage, id
qa = load_dataset("enelpol/rag-mini-bioasq", "question-answer-passages")["test"]       # 707 rows: question, answer, relevant_passage_ids

print(corpus[0])
print(qa[0])
```

**Exercise:** print one question, its answer, and the passages listed in `relevant_passage_ids`. Read them. This is exactly the job your system has to do: find those passages, then answer from them.

**Reference:** the [dataset card](https://huggingface.co/datasets/enelpol/rag-mini-bioasq/blob/main/README.md). If Git is rusty, the [freeCodeCamp Git and GitHub crash course](https://www.freecodecamp.org/news/git-and-github-crash-course/) covers everything you need.

## Stage 1: How LLMs work (1 day)

Goal: explain in two minutes what an LLM does, why it makes things up, and why giving it retrieved text fixes much of that. RAG exists because of the last point.

Watch in this order:

| # | What | Where | Length | Why |
| --- | --- | --- | --- | --- |
| 1 | [Intro to Large Language Models](https://www.youtube.com/watch?v=zjkBMFhNj_g), Andrej Karpathy | YouTube | \~1 hr | The big picture: next-token prediction, training, why models hallucinate |
| 2 | [But what is a GPT?](https://www.youtube.com/watch?v=wjZofJX0v4M), 3Blue1Brown | YouTube | \~27 min | Tokens, embeddings and the transformer, drawn visually |
| 3 | [Attention in transformers](https://www.youtube.com/watch?v=eMlx5fFNoYc), 3Blue1Brown | YouTube | \~26 min | How each token looks at the others; this is where context comes from |

Read:

- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/), Jay Alammar. Skim the diagrams if you already know CNNs and RNNs.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), Lewis et al. (2020). Read the abstract, Figure 1 and the introduction only. This is the paper that named RAG.

**Exercise:** ask your LLM five BioASQ questions with no context, and compare its answers with the reference answers. Note where it is wrong or confidently vague. Save these as `notes/no_context_baseline.md`. Later you will show the same questions answered correctly with retrieval, which makes a good before-and-after for your README.

**You should be able to explain:** what a token is, what a context window is, why an LLM can sound sure and still be wrong, and why pasting the right passages into the prompt helps.

## Stage 2: Embeddings and semantic search (1 day)

Goal: turn every passage into a vector, then find the passages closest in meaning to a question, using nothing but NumPy for the search.

Watch:

- [Word Embedding and Word2Vec, Clearly Explained](https://www.youtube.com/watch?v=viZrOnJclY0), StatQuest (YouTube, \~16 min). Why words and sentences can be points in space, where close means similar.

Read:

- [Sentence Transformers documentation](https://sbert.net): the Quickstart and the "Semantic Search" page. This is the library you will use.
- [Sentence-BERT paper](https://arxiv.org/abs/1908.10084), Reimers and Gurevych (2019). Abstract and Section 3 only: how a sentence becomes one vector.

**Exercise (`embed.py`):** start with the first 2,000 passages so it runs fast.

```python
import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")            # 384-dimensional vectors
passages = corpus["passage"][:2000]
P = model.encode(passages, normalize_embeddings=True)       # shape (2000, 384)

def search(question, k=5):
    q = model.encode([question], normalize_embeddings=True)[0]
    scores = P @ q                                          # cosine similarity, since vectors are unit length
    top = np.argsort(-scores)[:k]
    return [(corpus["id"][i], float(scores[i])) for i in top]
```

Try five questions and check by eye whether the returned passages answer them.

**You should be able to explain:** what an embedding is, why we normalise vectors, why cosine similarity becomes a plain dot product, and the weakness of dense search (it can miss exact terms such as a gene name or drug code). That weakness is why Stage 4 exists.

## Stage 3: Vector search with FAISS (half a day)

Goal: replace your NumPy search with a FAISS index over all 40,181 passages, saved to disk so you embed only once.

Read:

- [What is a vector database?](https://www.pinecone.io/learn/vector-database/), Pinecone. Exact versus approximate nearest-neighbour search, and why approximate is used at scale.
- [Semantic search with FAISS](https://huggingface.co/learn/nlp-course/chapter5/6), Hugging Face course. A worked example very close to your project.
- [FAISS: Getting started](https://github.com/facebookresearch/faiss/wiki/Getting-started), the official wiki. Read up to `IndexFlatIP` and `IndexFlatL2`.

**Exercise (`index.py`):**

```python
import faiss, numpy as np

P = model.encode(corpus["passage"], normalize_embeddings=True, batch_size=64, show_progress_bar=True)
index = faiss.IndexFlatIP(P.shape[1])     # inner product = cosine on unit vectors
index.add(P.astype("float32"))
faiss.write_index(index, "data/bioasq.faiss")
np.save("data/ids.npy", np.array(corpus["id"]))

scores, rows = index.search(q_vec.reshape(1, -1).astype("float32"), 5)
```

Embedding 40k passages takes roughly 15 to 30 minutes on a laptop CPU, so run it once and save the result. Check that FAISS returns the same top results as your NumPy version did on the first 2,000 passages.

**You should be able to explain:** what an index is, why `IndexFlatIP` is exact but slower at large scale, and what approximate indexes such as HNSW or IVF give up in exchange for speed.

## Stage 4: Keyword search (BM25) and hybrid retrieval (1 day)

Goal: add keyword search, then merge it with dense search so you catch both exact terms (gene names, drug codes) and paraphrases.

Read:

- [Practical BM25, Part 2: The BM25 Algorithm and its Variables](https://www.elastic.co/blog/practical-bm25-part-2-the-bm25-algorithm-and-its-variables), Elastic. The clearest walk-through of term frequency, inverse document frequency, and the `k1` and `b` settings.
- [rank-bm25](https://pypi.org/project/rank-bm25/) on PyPI: the small library you will use.
- [Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf), Cormack, Clarke and Buettcher (2009). Two pages; the formula is all you need.

Reciprocal Rank Fusion scores each passage by where it ranks in each list, ignoring the raw scores, which are on different scales:

```latex
\mathrm{RRF}(d) = \sum_{r \in \{\text{BM25},\,\text{dense}\}} \frac{1}{k + \mathrm{rank}_r(d)}, \qquad k = 60
```

**Exercise (`bm25.py`, `hybrid.py`):**

```python
from rank_bm25 import BM25Okapi

tokenized = [p.lower().split() for p in corpus["passage"]]
bm25 = BM25Okapi(tokenized)

def bm25_search(question, k=50):
    scores = bm25.get_scores(question.lower().split())
    return list(np.argsort(-scores)[:k])

def rrf(ranked_lists, k=60, top=5):
    fused = {}
    for ranked in ranked_lists:
        for rank, row in enumerate(ranked, start=1):
            fused[row] = fused.get(row, 0) + 1 / (k + rank)
    return sorted(fused, key=fused.get, reverse=True)[:top]

hybrid = rrf([bm25_search(q), dense_search(q, k=50)])
```

Find one question where BM25 wins and one where dense wins. Write both down: they make strong interview examples.

**You should be able to explain:** why BM25 finds exact terms that embeddings miss, why you cannot simply add BM25 and cosine scores together, and how RRF avoids that problem.

## Stage 5: RAG end to end (1.5 days)

Goal: question in, hybrid retrieval, a prompt built from the top passages, and an answer from Llama 3 that cites passage IDs or says it does not know.

Watch:

- [Learn RAG From Scratch](https://www.youtube.com/watch?v=sVcwVQRHIc8), freeCodeCamp with Lance Martin of LangChain (YouTube, \~2.5 hrs). Watch the overview, indexing, retrieval and generation parts now (roughly the first hour). The query-rewriting parts later are optional extras.

Read:

- [Chunking strategies for LLM applications](https://www.pinecone.io/learn/chunking-strategies/), Pinecone. BioASQ passages are already short, so you barely need chunking here, but interviewers will ask about it.
- [Lost in the Middle](https://arxiv.org/abs/2307.03172), Liu et al. (2023). Abstract and Figure 1: models use the start and end of a long context best, so send 3 to 5 good passages, not 20.

**Exercise (`rag.py`):** Ollama and Groq both accept the OpenAI client, so the same code works for either.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")   # Ollama
# client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_KEY)   # Groq

PROMPT = """Answer the question using ONLY the passages below.
Cite the passage IDs you used, like [12345].
If the passages do not contain the answer, say "I don't know".

{context}

Question: {question}
Answer:"""

def answer(question, k=5):
    rows = hybrid_search(question, top=k)
    context = "\n\n".join(f"[{ids[r]}] {passages[r]}" for r in rows)
    reply = client.chat.completions.create(
        model="llama3.2:3b",          # on Groq, e.g. "llama-3.1-8b-instant"
        messages=[{"role": "user", "content": PROMPT.format(context=context, question=question)}],
        temperature=0,
    )
    return reply.choices[0].message.content, [ids[r] for r in rows]
```

Re-run the five questions from Stage 1 and add the new answers to `notes/no_context_baseline.md` as your before-and-after.

**You should be able to explain:** each step of the pipeline, why temperature is 0, why the prompt tells the model it may say "I don't know", and why more context is not always better.

## Stage 6: Evaluating retrieval (1 day)

Goal: one table that shows, with numbers, whether hybrid retrieval beats BM25 and dense search alone. This is the strongest line on your CV, and it needs no LLM, so you can run all 707 test questions.

Read:

- [Evaluation Measures in Information Retrieval](https://www.pinecone.io/learn/offline-evaluation/), Pinecone. Recall@k, MRR and nDCG, with worked examples.

The two metrics you will report:

```latex
\text{Recall@}k = \frac{|\text{relevant} \cap \text{top-}k|}{|\text{relevant}|} \qquad \text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank of the first relevant passage for } q}
```

**Exercise (`eval_retrieval.py`):**

```python
def evaluate(search_fn, k=5):
    recalls, rr = [], []
    for row in qa:
        relevant = set(row["relevant_passage_ids"]) & corpus_ids   # keep only IDs that exist in the corpus
        if not relevant:
            continue
        found = [ids[r] for r in search_fn(row["question"], k)]
        recalls.append(len(relevant & set(found)) / len(relevant))
        first = next((i for i, pid in enumerate(found, 1) if pid in relevant), None)
        rr.append(1 / first if first else 0)
    return np.mean(recalls), np.mean(rr)
```

Run it for BM25, dense, and hybrid, at k = 5 and k = 10, and save a results table to `results/retrieval.csv` and the README. Your CV bullet will then read something like "hybrid retrieval raised Recall@5 from X to Y", with your real numbers.

**You should be able to explain:** the difference between Recall@k and MRR, why you evaluate retrieval separately from the answers, and what you would try next if hybrid did not win (a better embedding model, a re-ranker, or tuning `k` in RRF).

## Stage 7: Evaluating answers (1 day)

Goal: measure whether answers stick to the retrieved passages (faithfulness) and actually address the question (answer relevancy). First build a tiny LLM judge yourself, then use Ragas.

Read:

- [Ragas: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217), Es et al. (2023). Section 2 defines faithfulness and answer relevance; read it closely.
- [Ragas documentation](https://docs.ragas.io): "Get Started", then the faithfulness and answer relevancy metric pages.

Optional course: [Building and Evaluating Advanced RAG](https://www.deeplearning.ai/short-courses/building-evaluating-advanced-rag/), DeepLearning.AI (free, about 1 hour). It covers the "RAG triad" of context relevance, groundedness and answer relevance.

**Exercise part 1 (`judge.py`), from scratch:** faithfulness is "what share of the answer's claims are supported by the context".

```python
JUDGE = """Context:
{context}

Statement: {claim}

Is the statement fully supported by the context? Reply with only YES or NO."""

def faithfulness(answer_text, context):
    claims = [s.strip() for s in answer_text.split(".") if len(s.strip()) > 10]
    votes = [ask_llm(JUDGE.format(context=context, claim=c)).strip().upper().startswith("YES") for c in claims]
    return sum(votes) / len(votes) if votes else 0.0
```

**Exercise part 2 (`eval_answers.py`), with Ragas:** run faithfulness and answer relevancy on 50 test questions for your best retrieval setup. Ragas changes its API between versions, so follow the Get Started page for the version you install, and point its judge at your Groq or Ollama model. Save the scores to `results/answers.csv`.

**You should be able to explain:** what LLM-as-judge means, why a small judge model can be unreliable (it may be lenient, or biased towards long answers), why you spot-check 10 judgements by hand, and why you used 50 questions here but all 707 for retrieval.

## Stage 8: LangChain (1 day)

Goal: rebuild the same pipeline in LangChain, so you can say you know both the framework and what it does underneath. Companies' job posts ask for LangChain by name.

Read and watch:

- [Build a RAG app](https://python.langchain.com/docs/tutorials/rag/), the official LangChain tutorial.
- [LangChain: Chat with Your Data](https://www.deeplearning.ai/short-courses/langchain-chat-with-your-data/), DeepLearning.AI (free, about 1 hour). Loaders, splitters, vector stores and retrievers, in the order you have just built them yourself.

**Exercise (`rag_langchain.py`):** map each piece you wrote onto its LangChain equivalent.

| Your code | LangChain |
| --- | --- |
| `SentenceTransformer` in `embed.py` | `HuggingFaceEmbeddings` |
| FAISS index in `index.py` | `FAISS` vector store, `.as_retriever()` |
| `bm25.py` | `BM25Retriever` |
| `rrf()` in `hybrid.py` | `EnsembleRetriever` (it uses weighted Reciprocal Rank Fusion) |
| Prompt and LLM call in `rag.py` | `ChatPromptTemplate` piped into `ChatOllama` or `ChatGroq` |

```python
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

bm25 = BM25Retriever.from_texts(texts, metadatas=metas); bm25.k = 5
dense = faiss_store.as_retriever(search_kwargs={"k": 5})
hybrid = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5])
docs = hybrid.invoke("What is the function of the BRCA1 gene?")
```

Import paths move between LangChain versions; if an import fails, search the current docs for the class name. Check that the LangChain version returns roughly the same passages as your own code.

**You should be able to explain:** what LangChain saves you, what it hides, and when you would skip it (small pipelines, or when you need full control over retrieval).

## Stage 9: Serving and shipping (1.5 days)

Goal: anyone can clone the repo, run one Docker command, and ask questions through an API. The README shows your results and what you learned.

Watch and read:

- [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/), official docs. "First Steps", "Request Body" and "Path Operation Configuration" are enough.
- [Docker Tutorial for Beginners](https://www.youtube.com/watch?v=3c-iBn73dDE), TechWorld with Nana (YouTube, \~3 hrs). Watch the first hour: images, containers and writing a Dockerfile. You already used Docker for the text recogniser, so treat this as a refresher.
- [Docker: Get started](https://docs.docker.com/get-started/), official docs, for reference.

**Exercise (`app.py`, `Dockerfile`):**

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Biomedical RAG")

class Query(BaseModel):
    question: str
    k: int = 5

@app.post("/ask")
def ask(q: Query):
    text, sources = answer(q.question, k=q.k)
    return {"answer": text, "sources": sources}
```

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

Keep the FAISS index out of Git (add `data/` to `.gitignore`) and give a `build_index.py` script instead.

**README checklist:**

- [ ] One-paragraph summary and an architecture diagram
- [ ] How to run it: local, then Docker
- [ ] Retrieval results table: BM25, dense, hybrid; Recall@5, Recall@10, MRR
- [ ] Answer quality table: faithfulness and answer relevancy
- [ ] The before-and-after examples from Stage 1 and Stage 5
- [ ] "What did not work": one or two honest findings

When it is done, send me the numbers and I will update the CV bullet and add the repo link.

## Interview checklist

You are ready when you can answer each of these out loud in under a minute, using your own project as the example. Tick them off as you go.

- [ ] Walk me through your RAG project from question to answer.
- [ ] Why use retrieval at all instead of just asking the LLM?
- [ ] What is an embedding, and why cosine similarity?
- [ ] Why did you combine BM25 with dense search? Give a question where each one won.
- [ ] How does Reciprocal Rank Fusion work, and why not just add the scores?
- [ ] What is chunking, and how would chunk size change your results on longer documents?
- [ ] What do Recall@5 and MRR measure, and what were your numbers?
- [ ] What does faithfulness mean, and how does an LLM judge score it? What are the risks of an LLM judge?
- [ ] Your system gives a wrong answer. How do you work out whether retrieval or generation failed?
- [ ] How would you make it faster, or scale it to 10 million passages?
- [ ] What does LangChain do for you, and what did you build yourself first?
- [ ] How is it deployed, and what would you add for production (caching, logging, monitoring)?

The last two questions are where your AIBEE experience helps: you have already run Llama and Whisper on your own GPU server and dealt with latency, so connect the two stories.
