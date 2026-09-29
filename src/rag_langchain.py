"""Stage 8: the same RAG pipeline rebuilt in LangChain, to show what the framework does.

Run:  python src/rag_langchain.py ["your question"]

Mapping: our file -> LangChain equivalent
-----------------------------------------
  embed.py   Embedder           -> langchain_core.embeddings.Embeddings (we subclass it below)
  index.py   DenseRetriever     -> langchain_community.vectorstores.FAISS (.as_retriever())
  bm25.py    BM25               -> langchain_community.retrievers.BM25Retriever (rank_bm25 underneath)
  hybrid.py  RRF                -> langchain.retrievers.EnsembleRetriever (weighted RRF, c=60)
  rag.py     build_messages     -> ChatPromptTemplate
  llm.py     LLMClient          -> ChatOpenAI pointed at Groq's OpenAI-compatible endpoint
  llm.py     SQLite cache       -> set_llm_cache(SQLiteCache(...))
  rag.py     the pipeline       -> an LCEL chain:  inputs | prompt | llm | parser

LCEL (LangChain Expression Language): every component is a Runnable with
.invoke / .batch / .stream, and `a | b` pipes a's output into b. A dict of
Runnables runs them in parallel and collects the results.

Where the abstraction leaks / what it hides (the interview question)
--------------------------------------------------------------------
* No guardrails by default: no input checks, no citation validation. We
  bolt on our own check_output at the end.
* Hidden defaults: LangChain's FAISS uses L2 distance unless told otherwise.
  (On unit vectors L2 and inner product give the same ranking, but you have
  to KNOW that to be sure.) BM25Retriever tokenises with str.split() unless
  you pass preprocess_func, so "BRCA1," and "BRCA1" become different tokens.
* Rate limiting, retries and token accounting are scattered across
  provider-specific options rather than in one place you control.
* Debugging a failure means stepping through framework internals; our
  version is ~150 lines you can read top to bottom.
When to use it: prototyping fast, swapping vector stores and providers, using
its integrations. When not: a small pipeline you must fully understand, audit
and tune, which is exactly why we built it by hand first.
"""
import sys

import numpy as np

from config import (DATA_DIR, FINAL_K, CANDIDATES_K, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, RRF_K,
                    RRF_WEIGHT_BM25, RRF_WEIGHT_DENSE)


def build_chain():
    import faiss
    from langchain.retrievers import EnsembleRetriever
    from langchain_community.cache import SQLiteCache
    from langchain_community.docstore.in_memory import InMemoryDocstore
    from langchain_community.retrievers import BM25Retriever
    from langchain_community.vectorstores import FAISS
    from langchain_community.vectorstores.utils import DistanceStrategy
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.globals import set_llm_cache
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
    from langchain_openai import ChatOpenAI

    from bm25 import tokenize
    from config import INDEX_PATH, IDS_PATH
    from data import passages_and_ids
    from embed import Embedder
    from rag import SYSTEM_PROMPT, MAX_PASSAGE_WORDS

    class MiniLMEmbeddings(Embeddings):
        """Our Embedder behind LangChain's interface: two methods, nothing more."""
        def __init__(self):
            self.inner = Embedder()

        def embed_documents(self, texts):
            return self.inner.encode(texts).tolist()

        def embed_query(self, text):
            return self.inner.encode_query(text).tolist()

    passages, ids = passages_and_ids()
    docs = [Document(page_content=p, metadata={"id": pid}) for p, pid in zip(passages, ids)]

    # Reuse OUR saved FAISS index: LangChain's FAISS store is a thin wrapper
    # around the same library. The docstore maps FAISS row -> Document.
    index = faiss.read_index(str(INDEX_PATH))
    assert list(np.load(IDS_PATH)) == list(ids)
    vectorstore = FAISS(
        embedding_function=MiniLMEmbeddings(),
        index=index,
        docstore=InMemoryDocstore({str(i): d for i, d in enumerate(docs)}),
        index_to_docstore_id={i: str(i) for i in range(len(docs))},
        distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,   # our vectors are unit length: IP = cosine
    )
    dense = vectorstore.as_retriever(search_kwargs={"k": CANDIDATES_K})

    # preprocess_func=tokenize: without it BM25Retriever would split on spaces only.
    keyword = BM25Retriever.from_documents(docs, k=CANDIDATES_K, preprocess_func=tokenize)

    # EnsembleRetriever = weighted Reciprocal Rank Fusion, same weights as hybrid.py.
    hybrid = EnsembleRetriever(retrievers=[keyword, dense], weights=[RRF_WEIGHT_BM25, RRF_WEIGHT_DENSE], c=RRF_K)

    set_llm_cache(SQLiteCache(database_path=str(DATA_DIR / "langchain_cache.sqlite")))
    llm = ChatOpenAI(model=LLM_MODEL, base_url=LLM_BASE_URL, api_key=LLM_API_KEY,
                     temperature=0, max_tokens=400, max_retries=5)

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "Passages:\n\n{context}\n\nQuestion: {question}"),
    ])

    def format_docs(docs):
        return "\n\n".join(
            f'<passage id="{d.metadata["id"]}">\n{" ".join(d.page_content.split()[:MAX_PASSAGE_WORDS])}\n</passage>'
            for d in docs)

    top_k = hybrid | RunnableLambda(lambda d: d[:FINAL_K])

    # Retrieve once, keep the docs (for citations), and generate from them.
    chain = RunnableParallel(docs=top_k, question=RunnablePassthrough()).assign(
        answer=(RunnableLambda(lambda x: {"context": format_docs(x["docs"]), "question": x["question"]})
                | prompt | llm | StrOutputParser())
    )
    return chain


def main():
    from guardrails import check_output
    from rag import RAGPipeline

    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [
        "Which bacteria caused plague?",
        "Is capmatinib effective for glioblastoma?",
        "What is the mode of inheritance of nemaline myopathy?",
    ]
    print("building LangChain pipeline (BM25Retriever indexes 40k docs, ~1 min)...")
    chain = build_chain()
    ours = RAGPipeline(use_guard_classifier=False)

    for q in questions:
        out = chain.invoke(q)
        lc_ids = [d.metadata["id"] for d in out["docs"]]
        checked = check_output(out["answer"], lc_ids)           # our guardrail, bolted on
        mine = ours.answer(q)
        overlap = len(set(lc_ids) & set(mine.retrieved))
        print(f"\nQ: {q}")
        print(f"  LangChain top-5: {lc_ids}")
        print(f"  ours top-5:      {mine.retrieved}   overlap {overlap}/5")
        print(f"  LangChain answer: {checked.answer}")
        print(f"  ours answer:      {mine.answer}")


if __name__ == "__main__":
    main()
