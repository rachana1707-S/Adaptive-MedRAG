# Adaptive MedRAG

A chatbot that answers biomedical research questions from PubMed abstracts and shows the evidence it used.
It is built on retrieval-augmented generation (RAG): instead of answering from memory, a small language
model (Qwen2.5-1.5B-Instruct) is given the most relevant abstracts first. The abstracts (the 1,000
expert-labelled PubMedQA set) are split into adaptive, sentence- and section-aware chunks, searched with
BM25 keyword search and dense embeddings combined (hybrid), reranked with a cross-encoder, and then
passed to the model. The project compares these choices and measures how much retrieval helps.

## Two ways to run it

1. **Locally:** install once, then `python demo.py`. Works on Windows, macOS or Linux; a GPU is optional.
2. **Google Colab:** nothing to install; runs in the browser on a free Colab GPU.

### Option 1: run locally

Requires Python 3.10+. No CUDA is needed; for an NVIDIA GPU, install torch with the command from pytorch.org.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install torch               # Linux CPU-only: add --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python demo.py                  # the app with live answers, then open http://127.0.0.1:7860
python demo.py --saved-only     # instant offline preview: precomputed answers, no model download
python demo.py --cpu            # force the CPU
python demo.py --share          # also print a temporary public gradio.live link
python demo.py --cli --pubid 21645374   # original terminal demo (also --question "..." and --top-k N)
```

The first live start downloads the models (about 3.2 GB). Answers are much faster on a GPU than on a CPU.
`python app.py` takes the same options except `--cli`.

### Option 2: run on Google Colab

1. Open the [Colab notebook](https://colab.research.google.com/github/rachana1707-S/Adaptive-MedRAG/blob/main/colab_demo.ipynb)
   (`colab_demo.ipynb`).
2. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
3. Open the public `https://….gradio.live` link printed by the last cell (the first start takes a few minutes).

The notebook also runs the unit tests (`python -m pytest -q tests`) before starting the app; that cell is optional.

## Using the app

**Ask:** type a question, or click one in the *Example questions* card on the left to fill the box. The default answer is a short
explanation built from the retrieved abstracts; **Sources** shows each abstract with the matched passage
highlighted. When the evidence is too weak, the app says so instead of answering.

**Answer Mode** (*Settings* card): a short explanation (default) or *Yes / No / Maybe*, the one-word answer the project was
evaluated on. Every question uses the full pipeline: adaptive chunking, hybrid search and reranking.

Limits: only those 1,000 abstracts are searchable; the explanation mode was not evaluated and the 1.5B model
can misread an abstract. This is a research demo, not medical advice.

## Results

| Setup (900 PubMedQA test questions) | Accuracy |
|---|---|
| Always answer "yes" | 55.4% |
| No retrieval | 20.1% |
| Hybrid RAG, top 3 | 60.7% |
| Hybrid + cross-encoder reranking, top 3 | 61.8% |
| Correct abstract given (upper bound) | 60.7% |

## Other entry points

```bash
python show_results.py                    # all evaluation tables
python scripts/build_saved_examples.py    # re-record the offline preview answers
python -m pytest tests                    # unit tests (no model downloads)
```

| Path | Contents |
|---|---|
| `src/retrieval/` | BM25, dense, hybrid and chunk-level retrieval |
| `src/chunking/` | Fixed and adaptive chunking, cross-encoder reranker |
| `src/generation/` | Qwen loading, prompts, `answer_question`, explanation mode |
| `src/evaluation/` | Answer and retrieval metrics |
| `src/demo_app/` | App pipeline, saved examples, rendering |
| `notebooks/` | Experiments 01-04 |
| `colab_demo.ipynb` | Run the app on Google Colab |
| `results/` | Saved evaluation outputs |
