# Adaptive MedRAG

Retrieval-augmented question answering over biomedical research abstracts (PubMedQA).
Abstracts are split into fixed-size or adaptive (sentence- and section-aware) chunks, searched with
BM25, dense embeddings (all-MiniLM-L6-v2) or a hybrid of both, reranked with a cross-encoder, and
passed to Qwen2.5-1.5B-Instruct for the answer.

| Setup (900 PubMedQA test questions) | Accuracy |
|---|---|
| Always answer "yes" | 55.4% |
| No retrieval | 20.1% |
| Hybrid RAG, top 3 | 60.7% |
| Hybrid + cross-encoder reranking, top 3 | 61.8% |
| Correct abstract given (upper bound) | 60.7% |

## Setup

Python 3.10+ on Windows, macOS or Linux. A GPU is optional.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  macOS/Linux: source .venv/bin/activate
pip install torch               # Windows/macOS. Linux CPU-only: add --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

No CUDA is needed. For an NVIDIA GPU, install torch with the command from pytorch.org instead.

## Run the demo

```bash
python demo.py                # the app with live answers, then open http://127.0.0.1:7860
python demo.py --saved-only   # offline preview: precomputed answers, starts instantly, downloads nothing
python demo.py --cpu          # force the CPU
python demo.py --cli --pubid 21645374   # original terminal demo (also --question "..." and --top-k N)
python demo.py --share        # also print a temporary public gradio.live link
```

`python app.py` takes the same options as `python demo.py` without `--cli`.
`--saved-only` needs only `gradio` (no torch or model download).

The first live start downloads PubMedQA and the models (about 3.2 GB) and builds the search index,
which is saved in `app_data/index/` and reused on later starts. Measured on a laptop with an
RTX 3050: startup about 15-25 s, an answer about 4 s; on its CPU, about 40-60 s per answer.
If the model cannot be loaded, the app opens the offline preview instead.

**Ask** — type a question or click an example. The default answer is a short explanation built from
the retrieved abstracts (adaptive chunks, hybrid search, reranking, top 3). Sources shows each
abstract with the matched passage highlighted. When the best source scores too low, the app says
there is not enough evidence instead of answering.

**Advanced settings** — answer mode (short explanation, experimental; or Yes / No / Maybe, the
evaluated setup), chunking (adaptive, fixed-size, or whole abstracts as the evaluated baseline),
retrieval (hybrid, BM25, dense), reranking, number of abstracts, and a comparison without retrieval.

**Results** — the saved evaluation results from `results/`.

Limits: only 1,000 PubMedQA abstracts are searchable; the explanation mode was not evaluated and the
1.5B model can still misread an abstract; this is a research demo, not medical advice.

## Google Colab

Open `notebooks/colab_demo.ipynb` in Colab (File → Open notebook → GitHub), choose
**Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. The last cell starts the app
with `--share` and prints a public `https://….gradio.live` link to open. The first start takes a few
minutes to download the models; without a GPU it falls back to the CPU. Set `BRANCH` in the first
code cell to the branch you want to run.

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
| `notebooks/` | Experiments 01-04 and a Colab demo |
| `results/` | Saved evaluation outputs |
