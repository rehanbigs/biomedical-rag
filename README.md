# Biomedical RAG

A retrieval-augmented question answering system over the BioASQ biomedical
literature corpus (40,181 passages, 707 evaluated questions).

Built from scratch — dense retrieval, BM25 and Reciprocal Rank Fusion are
implemented in plain NumPy/Python before any framework is introduced — then
rebuilt in LangChain and served behind a FastAPI endpoint.

> **Status: in progress.** Stage 0 of 9 complete. Results tables below are
> filled in as the evaluation stages land.

## Architecture

```
question
   |
   +--> BM25 keyword search      --> top 50 ---+
   |                                            +--> Reciprocal Rank Fusion --> top 5 passages
   +--> dense vector search (FAISS) --> top 50 -+                                     |
                                                                                      v
                                                             prompt with cited passages --> Llama 3 --> answer + [passage ids]
```

## Results

### Retrieval (all 707 questions) — Stage 6

| Method | Recall@5 | Recall@10 | MRR |
| --- | --- | --- | --- |
| BM25 | _tbd_ | _tbd_ | _tbd_ |
| Dense (all-MiniLM-L6-v2) | _tbd_ | _tbd_ | _tbd_ |
| Hybrid (RRF) | _tbd_ | _tbd_ | _tbd_ |

### Answer quality (50 questions) — Stage 7

| Metric | Score |
| --- | --- |
| Faithfulness | _tbd_ |
| Answer relevancy | _tbd_ |

## Setup

```bash
conda create -n biomedical-rag python=3.10 -y && conda activate biomedical-rag
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

cp .env.example .env     # then paste your free Groq API key into .env
```

Build the index (one-off, ~20-30 min on CPU — the index is not committed):

```bash
python src/build_index.py
```

Ask a question:

```bash
python src/rag.py "What is the function of the BRCA1 gene?"
```

## Run with Docker

_tbd — Stage 9_

## Repository layout

| Path | Stage | What it does |
| --- | --- | --- |
| `src/config.py` | 0 | Paths, dataset names, LLM settings |
| `src/explore_data.py` | 0 | Inspect the dataset |
| `src/embed.py` | 2 | Passages to vectors, cosine search in NumPy |
| `src/index.py` | 3 | FAISS index over all 40k passages |
| `src/bm25.py` | 4 | Keyword search |
| `src/hybrid.py` | 4 | Reciprocal Rank Fusion |
| `src/rag.py` | 5 | Retrieve, prompt, generate with citations |
| `src/eval_retrieval.py` | 6 | Recall@k and MRR |
| `src/judge.py` | 7 | Hand-rolled LLM-as-judge faithfulness |
| `src/eval_answers.py` | 7 | Ragas faithfulness and answer relevancy |
| `src/rag_langchain.py` | 8 | The same pipeline in LangChain |
| `src/app.py` | 9 | FastAPI service |
| `notes/` | — | Learning notes and before/after examples |
| `results/` | — | Evaluation output (CSV) |

## What did not work

_tbd — honest findings go here._

## Dataset

[`enelpol/rag-mini-bioasq`](https://huggingface.co/datasets/enelpol/rag-mini-bioasq)
