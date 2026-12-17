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

The first live start downloads the data and models (about 3.2 GB) and builds a search index that is reused
afterwards. On a laptop RTX 3050 an answer takes about 4 s; on a CPU, about 40-60 s. If the model cannot be
loaded, the app opens the offline preview instead. `python app.py` takes the same options except `--cli`.

### Option 2: run on Google Colab

1. Open the [Colab notebook](https://colab.research.google.com/github/rachana1707-S/Adaptive-MedRAG/blob/main/notebooks/colab_demo.ipynb)
   (`notebooks/colab_demo.ipynb`).
2. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
3. Open the public `https://….gradio.live` link printed by the last cell (the first start takes a few minutes).

## Using the app

**Ask:** type a question or pick one under *Example questions to ask*. The default answer is a short
explanation built from the retrieved abstracts; **Sources** shows each abstract with the matched passage
highlighted. When the evidence is too weak, the app says so instead of answering.

**Advanced settings:** answer mode (short explanation, experimental; or Yes / No / Maybe, the evaluated
setup), chunking (adaptive, fixed-size, whole abstracts), retrieval (hybrid, BM25, dense), reranking,
number of abstracts, and a comparison without retrieval. **Evaluation results** shows the saved scores below.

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
| `notebooks/` | Experiments 01-04 and the Colab demo |
| `results/` | Saved evaluation outputs |
