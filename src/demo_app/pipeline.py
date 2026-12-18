"""
Live pipeline for app.py: chunking -> BM25 / dense / hybrid retrieval -> cross-encoder reranking -> Qwen.

Everything is loaded once per app session. Chunk embeddings are saved under app_data/index/ and
reused on restart; they are rebuilt only when the corpus, chunking settings or embedding model change.
Retrieval runs over chunks, then each result is mapped back to its parent abstract; the model reads the
full abstracts, as in the evaluated generation runs.
"""

import hashlib
import json
import os
import time

import numpy as np


MODE_LABEL = "label"
MODE_EXPLAIN = "explain"
CHUNKINGS = ("adaptive", "fixed", "whole")
RETRIEVALS = ("hybrid", "bm25", "dense")
DEFAULTS = {"mode": MODE_EXPLAIN, "chunking": "adaptive", "retrieval": "hybrid",
            "rerank": True, "top_k": 3, "compare_no_rag": False}

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_TOKENS = 256
CHUNK_OVERLAP = 50
# candidate pools used in the experiments: 20 abstracts (notebook 03), 100 chunks (notebook 04)
CANDIDATES = {"whole": 20, "fixed": 100, "adaptive": 100}
INDEX_DIR = os.path.join("app_data", "index")
INDEX_VERSION = 1
# reranker score below which the best source is treated as not answering the question
MIN_RERANK_SCORE = 0.0

# Test-split questions the default pipeline answers correctly, and one outside the corpus
# that shows the insufficient-evidence response.
EXAMPLES = [
    {"pubid": "12121321", "question": "Do mossy fibers release GABA?"},
    {"pubid": "21689015", "question": "Can dogs prime autistic children for therapy?"},
    {"pubid": "17051586", "question": "Can folic acid protect against congenital heart defects in Down syndrome?"},
    {"pubid": "23414523", "question": "Does binge drinking during early pregnancy increase the risk of psychomotor deficits?"},
    {"pubid": "23347337", "question": "Is intensive chemotherapy safe for rural cancer patients?"},
    {"pubid": "20497880", "question": "Is transurethral catheterisation the ideal method of bladder drainage?"},
    {"pubid": "25432938", "question": "Did Chile's traffic law reform push police enforcement?"},
    {"pubid": None, "question": "Does coffee cause pancreatic cancer?"},
]


# Lowercasing and removing extra spaces so questions can be compared
def normalize_question(question):
    return " ".join(question.lower().split())


# Hashing the corpus and settings to check if the saved index is still valid
def index_fingerprint(corpus, chunking, tokenizer_name):
    corpus_hash = hashlib.sha256()
    for doc_id, doc in corpus.items():
        corpus_hash.update(doc_id.encode() + b"\0" + doc["text"].encode() + b"\0")
    config = {"version": INDEX_VERSION, "chunking": chunking, "tokens": CHUNK_TOKENS,
              "overlap": CHUNK_OVERLAP, "tokenizer": tokenizer_name,
              "embedding_model": EMBEDDING_MODEL, "corpus": corpus_hash.hexdigest()}
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


# Loading the saved index, or None if it is missing or out of date
def load_index(folder, fingerprint):
    try:
        with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as file:
            if json.load(file)["fingerprint"] != fingerprint:
                return None
        with open(os.path.join(folder, "chunks.json"), encoding="utf-8") as file:
            chunks = json.load(file)
        embeddings = np.load(os.path.join(folder, "embeddings.npy"))
    except (OSError, ValueError, KeyError):
        return None
    return (chunks, embeddings) if len(chunks) == len(embeddings) else None


# Saving the chunks and embeddings so they do not need to be built again
def save_index(folder, fingerprint, chunks, embeddings):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "chunks.json"), "w", encoding="utf-8") as file:
        json.dump(chunks, file)
    np.save(os.path.join(folder, "embeddings.npy"), embeddings)
    # written last, so an interrupted save is never reused
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as file:
        json.dump({"fingerprint": fingerprint, "chunks": len(chunks),
                   "embedding_model": EMBEDDING_MODEL}, file)


# Splitting every abstract into chunks (whole, fixed or adaptive)
def make_chunks(corpus, sections, chunking, tokenizer, nlp):
    from src.chunking.adaptive_chunking import adaptive_chunking
    from src.chunking.fixed_chunking import fixed_size_chunking

    chunks = []
    for doc_id, doc in corpus.items():
        if chunking == "whole":
            chunks.append({"chunk_id": doc_id, "doc_id": doc_id, "text": doc["text"],
                           "metadata": {"chunking_method": "whole"}})
            continue
        chunk_doc = {"doc_id": doc_id, "text": doc["text"], "source": "pubmedqa", "sections": sections[doc_id]}
        if chunking == "fixed":
            chunks.extend(fixed_size_chunking(chunk_doc, tokenizer, chunk_size=CHUNK_TOKENS, overlap=CHUNK_OVERLAP))
        else:
            chunks.extend(adaptive_chunking(chunk_doc, tokenizer, nlp, max_tokens=CHUNK_TOKENS))
    return chunks


class Prefetched:
    """Hands already-retrieved abstracts to answer_question / explain_question."""

    # Storing the abstracts that were already retrieved
    def __init__(self, docs):
        self.docs = docs

    # Returning the first top_k stored abstracts
    def search(self, query, top_k=5):
        return self.docs[:top_k]


# Running the full app pipeline: retrieval, reranking and the language model
class LivePipeline:

    # Starting with an empty pipeline, the models are loaded later
    def __init__(self, index_dir=INDEX_DIR, log=print):
        self.index_dir = index_dir
        self.log = log
        self.indexes = {}
        self.loaded = False

    # Loading the dataset and all the models
    def load(self):
        import spacy
        from datasets import load_dataset
        from sentence_transformers import SentenceTransformer

        from src.chunking.reranker import CrossEncoderReranker
        from src.generation.llm import MODEL_NAME, load_model
        from src.generation.rag_pipeline import answer_question, build_pubmedqa_corpus

        start = time.perf_counter()
        self.log("Loading PubMedQA...")
        labeled_data = load_dataset("qiaojin/PubMedQA", "pqa_labeled")["train"]
        self.corpus = build_pubmedqa_corpus(labeled_data)
        self.sections = {str(row["pubid"]): row["context"]["contexts"] for row in labeled_data}
        self.references = {normalize_question(row["question"]): (str(row["pubid"]), row["final_decision"])
                           for row in labeled_data}

        self.log("Loading retrieval models...")
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.reranker = CrossEncoderReranker()
        self.tokenizer_for_chunks = self.reranker.model.tokenizer
        self.nlp = spacy.blank("en")
        self.nlp.add_pipe("sentencizer")
        self.get_index(DEFAULTS["chunking"])

        self.log("Loading " + MODEL_NAME + "...")
        self.tokenizer, self.model = load_model()
        answer_question("warm up", self.tokenizer, self.model)
        self.reranker.rerank("warm up", [{"doc_id": "x", "text": "warm up"}], top_k=1)

        self.loaded = True
        self.log(f"Ready on {self.model.device.type} in {time.perf_counter() - start:.0f} s.")

    # Building or loading the search index for one chunking method
    def get_index(self, chunking):
        if chunking in self.indexes:
            return self.indexes[chunking]

        from src.retrieval.bm25 import BM25Retriever
        from src.retrieval.chunked import build_chunk_corpus
        from src.retrieval.dense import DenseRetriever
        from src.retrieval.hybrid import HybridRetriever

        folder = os.path.join(self.index_dir, chunking)
        fingerprint = index_fingerprint(self.corpus, chunking, self.tokenizer_for_chunks.name_or_path)
        saved = load_index(folder, fingerprint)

        if saved is not None:
            chunks, embeddings = saved
            chunk_corpus, parent_ids = build_chunk_corpus(chunks, self.corpus)
            dense = DenseRetriever(chunk_corpus, model=self.embedder, document_embeddings=embeddings)
            self.log(f"Reused saved {chunking} index ({len(chunks)} chunks).")
        else:
            self.log(f"Building {chunking} index (saved for next time)...")
            chunks = make_chunks(self.corpus, self.sections, chunking, self.tokenizer_for_chunks, self.nlp)
            chunk_corpus, parent_ids = build_chunk_corpus(chunks, self.corpus)
            dense = DenseRetriever(chunk_corpus, model=self.embedder)
            save_index(folder, fingerprint, chunks, dense.document_embeddings)

        bm25 = BM25Retriever(chunk_corpus)
        self.indexes[chunking] = {"bm25": bm25, "dense": dense, "hybrid": HybridRetriever(bm25, dense),
                                  "parents": parent_ids, "chunks": chunk_corpus}
        return self.indexes[chunking]

    # Searching for the top abstracts for a question
    def retrieve(self, question, chunking, retrieval, rerank, top_k):
        from src.retrieval.chunked import search_chunked_documents

        index = self.get_index(chunking)
        hits = search_chunked_documents(question, index[retrieval], index["parents"], self.reranker,
                                        top_k=top_k, candidate_k=CANDIDATES[chunking], use_reranking=rerank)
        return [{"rank": hit["rank"], "doc_id": hit["doc_id"], "chunk_id": hit["chunk_id"],
                 "passage": hit["text"], "text": self.corpus[hit["doc_id"]]["text"],
                 "score": hit.get("retrieval_score", hit.get("score")),
                 "rerank_score": hit.get("rerank_score")} for hit in hits]

    # Answering a question with the chosen settings
    def run(self, question, mode=DEFAULTS["mode"], chunking=DEFAULTS["chunking"],
            retrieval=DEFAULTS["retrieval"], rerank=DEFAULTS["rerank"], top_k=DEFAULTS["top_k"],
            compare_no_rag=DEFAULTS["compare_no_rag"]):
        from src.generation.explain import explain_question
        from src.generation.rag_pipeline import answer_question

        start = time.perf_counter()
        sources = self.retrieve(question, chunking, retrieval, rerank, top_k)
        retrieval_ms = round((time.perf_counter() - start) * 1000)

        weak = not sources or (rerank and sources[0]["rerank_score"] < MIN_RERANK_SCORE)
        docs = Prefetched([{"doc_id": s["doc_id"], "rank": s["rank"], "text": s["text"]} for s in sources])

        no_rag = None
        if mode == MODE_LABEL:
            result = answer_question(question, self.tokenizer, self.model, retriever=docs,
                                     top_k=len(sources), with_reason=True)
            answer = {"label": result["prediction"], "reason": result["reason"]}
            if compare_no_rag:
                result = answer_question(question, self.tokenizer, self.model, with_reason=True)
                no_rag = {"label": result["prediction"], "reason": result["reason"]}
        elif weak:
            answer = {"text": None, "cited_ranks": []}
        else:
            result = explain_question(question, self.tokenizer, self.model, retriever=docs, top_k=len(sources))
            answer = {"text": result["answer"], "cited_ranks": result["cited_ranks"]}

        reference = None
        found = self.references.get(normalize_question(question))
        if found:
            ranks = [s["rank"] for s in sources if s["doc_id"] == found[0]]
            reference = {"pubid": found[0], "gold_answer": found[1], "gold_doc_rank": ranks[0] if ranks else None}

        total_ms = round((time.perf_counter() - start) * 1000)
        return {
            "question": question,
            "settings": {"mode": mode, "chunking": chunking, "retrieval": retrieval, "rerank": rerank,
                         "top_k": top_k, "compare_no_rag": compare_no_rag},
            "answer": answer,
            "no_rag": no_rag,
            "weak_evidence": bool(weak),
            "sources": sources,
            "timing": {"retrieval_ms": retrieval_ms, "generation_ms": total_ms - retrieval_ms, "total_ms": total_ms},
            "reference": reference,
        }
