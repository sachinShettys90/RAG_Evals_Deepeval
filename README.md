# RAG Retriever Evaluation with DeepEval

Evaluating the **retrieval stage** of a RAG pipeline built over YouTube transcripts. The project indexes transcripts into a Chroma vector store, generates a synthetic golden dataset with [DeepEval](https://deepeval.com/docs/introduction), and measures retriever quality with **Contextual Recall** and **Contextual Precision**, then tunes chunking, `k`, and reranking and compares runs.

> The generator (answer-writing LLM) is intentionally **not** evaluated here. This repo isolates and measures the retriever only.

---

## How it works

```mermaid
flowchart LR
    A[YouTube transcripts] --> B[Text splitter<br/>chunk size / overlap]
    B --> C[OpenAI embeddings<br/>text-embedding-3-large]
    C --> D[(Chroma vector store)]
    D --> E[Retriever<br/>top-k]
    E -.optional.-> F[Reranker]
    G[DeepEval Synthesizer] --> H[(Golden dataset JSON)]
    H --> I[eval_retriever.py]
    E --> I
    F -.-> I
    I --> J[Contextual Recall<br/>Contextual Precision]
```

1. **Retriever** (`src/retriever.py`): loads the YouTube transcripts, chunks them, embeds them with `text-embedding-3-large`, stores them in Chroma, and returns the top **5** results per query.
2. **Golden dataset** (`goldens/generate_goldens_DeepEval.py`): uses `deepeval.synthesizer` to generate questions and expected outputs from the transcripts and writes them to `goldens/retriever_deepeval_goldens.json`.
3. **Evaluation** (`evals/eval_retriever.py`): runs every golden question through the retriever and scores the retrieved context with DeepEval metrics (threshold **0.7**).

---

## Project structure

```
RAG_Evals_Deepeval/
├── src/
│   └── retriever.py                      # ingestion + Chroma vector store + top-k retrieval
├── goldens/
│   ├── generate_goldens_DeepEval.py      # synthetic golden dataset generator
│   └── retriever_deepeval_goldens.json   # generated golden dataset (evaluation input)
├── evals/
│   └── eval_retriever.py                 # DeepEval retriever evaluation
├── pyproject.toml
└── .env                                  # API keys (not committed)
```

## Tech stack

Python 3.11 · [uv](https://docs.astral.sh/uv/) · [DeepEval](https://deepeval.com/docs/introduction) · ChromaDB · LangChain (`langchain-openai`, `langchain-chroma`, `langchain-text-splitters`, `langchain-core`) · OpenAI · sentence-transformers · pytest · python-dotenv

---

## Setup

```bash
# 1. Clone
git clone https://github.com/sachinShettys90/RAG_Evals_Deepeval.git
cd RAG_Evals_Deepeval

# 2. Install dependencies (creates .venv from pyproject.toml / uv.lock)
uv sync
```

Starting from scratch instead of cloning:

```bash
uv init --python 3.11
uv add langchain-openai langchain-chroma langchain-text-splitters langchain-core chromadb openai sentence-transformers deepeval pytest python-dotenv
```

### Environment variables

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
```

---

## Usage

Run all commands from the **project root**.

**1. Generate the golden dataset** (only needed once, or when the transcripts change)

```bash
uv run python -m goldens.generate_goldens_DeepEval
```

**2. Evaluate the retriever**

```bash
uv run python -m evals.eval_retriever
```

On Windows use `python`, not `python3` (`python3` is a Microsoft Store shortcut).

The run prints a per-test-case breakdown, aggregate metrics (average score, pass rate, and case count per metric), and a final per-metric summary.

### Metrics

| Metric | What it measures |
|---|---|
| **Contextual Recall** | Does the retrieved context contain the information needed to produce the expected answer? |
| **Contextual Precision** | Are the relevant chunks ranked above the irrelevant ones in the retrieved list? |

Pass threshold for both: **0.7**. A test case passes only if both metrics pass.

---

## Tuning experiments

> **Important:** after changing chunk size, overlap, or the embedding model, **delete the existing Chroma vector store and re-run the evaluation** so the documents are re-indexed with the new settings. Update the same chunk parameters in `evals/eval_retriever.py` as well.

| Run | Chunk size | Overlap | K | Reranker | Contextual Recall (avg) | Contextual Precision (avg) | Test cases passed |
|---|---|---|---|---|---|---|---|
| 1. Baseline | 750 | 100 | 5 | No | 0.80 | 0.80 | 12 / 15 (80.0%) |
| 2. Larger chunks | 1000 | 150 | 5 | No | 0.97 | 0.83 | 13 / 15 (86.7%) |
| 3. With reranker | 1000 | 150 | 5 | Yes | 0.99 | 0.85 | 13 / 15 (86.7%) |

### Takeaways

- **Larger chunks gave the biggest jump.** Moving from 750/100 to 1000/150 lifted average Contextual Recall from 0.80 to 0.97 and Contextual Precision from 0.80 to 0.83, and one more test case passed.
- **Reranking added a smaller improvement.** Both averages rose slightly (recall 0.99, precision 0.85), but the number of passing test cases stayed at 13 / 15.
- **Typical failures in an early baseline run:** multi-part or comparison-style questions (for example "why wouldn't I just pick the top model on the benchmarks?") where irrelevant nodes rank above relevant ones, and questions whose expected answer spans content not covered by the top-5 chunks.

---

## Roadmap

- [ ] Compare embedding models (for example `text-embedding-3-small` vs `text-embedding-3-large`)
- [ ] Try `K=3` combined with a tuned reranker to improve precision
- [ ] Evaluate the generator with Faithfulness and Answer Relevancy
- [ ] Grow the golden dataset beyond 15 cases for more stable pass rates

---

## References

- [DeepEval documentation](https://deepeval.com/docs/introduction): the LLM evaluation framework used for the golden dataset synthesizer and the Contextual Recall / Contextual Precision metrics.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Python was not found` when running `python3` on Windows | Use `python` or `uv run python`. Optionally disable the Store alias in *Settings → Apps → Advanced app settings → App execution aliases*. |
| `No module named evals` | Run from the project root and use `python -m evals.eval_retriever`. Add an empty `evals/__init__.py` if needed. |
| `Shared locks on Windows require the win32 extra` warning | `uv add portalocker` (the warning is harmless but this removes it). |
| `Failed to install ... Access is denied` during `uv sync` on Windows | Antivirus is locking uv's temp files. Set `UV_LINK_MODE=copy`, point `UV_CACHE_DIR` / `TEMP` to the same drive as the project, and exclude those folders in Windows Defender. |
| Metrics don't change after editing chunk settings | Delete the old Chroma store so documents are re-embedded. |



NOTE:
evals\eval_generator.py we are using this eval to evaluate the generator.py using the golden data set goldens\faithfulness_goldens.json 



============================================================
generator  (per-metric summary)
============================================================
  Faithfulness               pass_rate=  100%  avg=0.96  n=15
  Answer Relevancy           pass_rate=  100%  avg=0.98  n=15
============================================================

# RAG pipeline level evalution
evaluation matric evals\eval_rag_pipeline.py and src\rag_pipeline.py for rag pipeline 

rag pipeline evaluation matric

rag_pipeline  (per-metric summary)
============================================================
  Contextual Relevancy       pass_rate=    7%  avg=0.46  n=15
  Faithfulness               pass_rate=  100%  avg=0.96  n=15
  Answer Relevancy           pass_rate=   93%  avg=0.91  n=15
============================================================


# Application level evalution
eval_application.py for evaluation and we have golden data set goldens\correctness_goldens.json

application  (per-metric summary)
============================================================
  Correctness [GEval]        pass_rate=   93%  avg=0.88  n=15
  Completeness [GEval]       pass_rate=   87%  avg=0.75  n=15
  Style [GEval]              pass_rate=   67%  avg=0.73  n=15
============================================================

