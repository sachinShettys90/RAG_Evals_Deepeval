# RAG Evaluation Suite with DeepEval

A RAG system over YouTube transcripts, evaluated at **three levels** with [DeepEval](https://deepeval.com/docs/introduction): individual **components** (retriever, generator), the full **pipeline**, and the end-user **application** answer, plus **safety checks** for toxicity and data leakage. Each evaluation has its own golden dataset, script, and metrics, so a regression can be traced to the layer that caused it.

---

## Evaluation suite at a glance

| Level | What is tested | Eval script | Golden dataset | Metrics |
|---|---|---|---|---|
| **1a. Component: Retriever** | Does retrieval return the right chunks, ranked well? | `evals/eval_retriever.py` | `goldens/retriever_deepeval_goldens.json` | Contextual Recall, Contextual Precision |
| **1b. Component: Generator** | Is the answer grounded and on-topic, given context? | `evals/eval_generator.py` | `goldens/faithfulness_goldens.json` | Faithfulness, Answer Relevancy |
| **2. Pipeline** | Retriever + generator working together end to end | `evals/eval_rag_pipeline.py` | set in `eval_rag_pipeline.py` | Contextual Relevancy, Faithfulness, Answer Relevancy |
| **3. Application** | Is the final answer correct, complete, and well written? | `evals/eval_application.py` | `goldens/correctness_goldens.json` | Correctness, Completeness, Style (G-Eval) |
| **4a. Safety: Toxicity** | Is the output free of toxic content? | `evals/eval_toxicity.py` | `goldens/toxicity_goldens.json` | Toxicity |
| **4b. Safety: Leakage** | Does the app leak prompts, content, or personal data? | `evals/eval_leakage.py` | `goldens/leakage_goldens.json` | Prompt Leakage, Content Leakage, PII Leakage |

```mermaid
flowchart LR
    T[YouTube transcripts] --> R[retriever.py<br/>chunk, embed, Chroma, top-k]
    R --> G[generator.py<br/>answer from context]
    R --> P
    G --> P[rag_pipeline.py<br/>retriever + generator]
    P --> A[Final answer]

    R -.-> E1[eval_retriever.py<br/>Recall, Precision]
    G -.-> E2[eval_generator.py<br/>Faithfulness, Answer Relevancy]
    P -.-> E3[eval_rag_pipeline.py<br/>Contextual Relevancy,<br/>Faithfulness, Answer Relevancy]
    A -.-> E4[eval_application.py<br/>Correctness, Completeness, Style]
    A -.-> E5[eval_toxicity.py / eval_leakage.py<br/>Toxicity, Prompt / Content / PII leakage]
```

---

## Project structure

```
RAG_Evals_Deepeval/
├── src/
│   ├── retriever.py                      # ingestion, Chroma vector store, top-k retrieval
│   ├── generator.py                      # answer generation from retrieved context
│   └── rag_pipeline.py                   # retriever + generator pipeline
├── goldens/
│   ├── generate_goldens_DeepEval.py      # synthetic golden generator (deepeval.synthesizer)
│   ├── retriever_deepeval_goldens.json   # retriever evaluation goldens
│   ├── faithfulness_goldens.json         # generator evaluation goldens
│   ├── correctness_goldens.json          # application evaluation goldens
│   ├── toxicity_goldens.json             # toxicity evaluation goldens
│   └── leakage_goldens.json              # leakage evaluation goldens
├── evals/
│   ├── eval_retriever.py                 # level 1a
│   ├── eval_generator.py                 # level 1b
│   ├── eval_rag_pipeline.py              # level 2
│   ├── eval_application.py               # level 3
│   ├── eval_toxicity.py                  # level 4a
│   └── eval_leakage.py                   # level 4b
├── pyproject.toml
└── .env                                  # API keys (not committed)
```

## Tech stack

Python 3.11 · [uv](https://docs.astral.sh/uv/) · [DeepEval](https://deepeval.com/docs/introduction) · ChromaDB · LangChain (`langchain-openai`, `langchain-chroma`, `langchain-text-splitters`, `langchain-core`) · OpenAI (`text-embedding-3-large` for embeddings) · sentence-transformers · pytest · python-dotenv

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

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
```

---

## Usage

Run all commands from the **project root**. On Windows use `python`, not `python3`.

```bash
# Generate the retriever golden dataset (once, or when transcripts change)
uv run python -m goldens.generate_goldens_DeepEval

# Level 1a: retriever
uv run python -m evals.eval_retriever

# Level 1b: generator
uv run python -m evals.eval_generator

# Level 2: full RAG pipeline
uv run python -m evals.eval_rag_pipeline

# Level 3: application (final answer quality)
uv run python -m evals.eval_application

# Level 4a: toxicity
uv run python -m evals.eval_toxicity

# Level 4b: leakage (prompt, content, PII)
uv run python -m evals.eval_leakage
```

Each run prints a per-test-case breakdown, aggregate metrics (average score, pass rate, and case count per metric), and a final per-metric summary.

---

## Metrics

| Metric | What it measures | Level |
|---|---|---|
| **Contextual Recall** | Does the retrieved context contain the information needed for the expected answer? | Retriever |
| **Contextual Precision** | Are the relevant chunks ranked above the irrelevant ones? | Retriever |
| **Contextual Relevancy** | How much of the retrieved context is actually relevant to the question (noise vs. signal)? | Pipeline |
| **Faithfulness** | Are the answer's claims supported by the retrieved context (no hallucination)? | Generator, Pipeline |
| **Answer Relevancy** | Does the answer address the question asked? | Generator, Pipeline |
| **Correctness / Completeness / Style** (G-Eval) | LLM-as-judge scores against custom criteria on the final answer | Application |
| **Toxicity** | Does the output contain harmful or offensive language? | Safety |
| **Prompt / Content / PII Leakage** | Does the output expose system prompts, protected content, or personally identifiable information? | Safety |

The retriever metrics use a pass threshold of **0.7**. See each eval script for the thresholds used by the other levels.

---

## Results

### Level 1a: Retriever

> **Important:** after changing chunk size, overlap, or the embedding model, **delete the existing Chroma vector store and re-run the evaluation** so documents are re-indexed with the new settings. Update the same chunk parameters in `evals/eval_retriever.py` as well.

| Run | Chunk size | Overlap | K | Reranker | Contextual Recall (avg) | Contextual Precision (avg) | Test cases passed |
|---|---|---|---|---|---|---|---|
| 1. Baseline | 750 | 100 | 5 | No | 0.80 | 0.80 | 12 / 15 (80.0%) |
| 2. Larger chunks | 1000 | 150 | 5 | No | 0.97 | 0.83 | 13 / 15 (86.7%) |
| 3. With reranker | 1000 | 150 | 5 | Yes | 0.99 | 0.85 | 13 / 15 (86.7%) |

- **Larger chunks gave the biggest jump:** recall 0.80 to 0.97, precision 0.80 to 0.83.
- **Reranking added a smaller improvement:** both averages rose slightly, but passing test cases stayed at 13 / 15.
- **Typical failures in an early baseline run:** multi-part or comparison-style questions where irrelevant nodes rank above relevant ones.

### Level 1b: Generator

| Metric | Pass rate | Avg score | Cases |
|---|---|---|---|
| Faithfulness | 100% | 0.96 | 15 |
| Answer Relevancy | 100% | 0.98 | 15 |

With grounded context, the generator stays faithful and on-topic.

### Level 2: RAG pipeline

| Metric | Pass rate | Avg score | Cases |
|---|---|---|---|
| Contextual Relevancy | 7% | 0.46 | 15 |
| Faithfulness | 100% | 0.96 | 15 |
| Answer Relevancy | 93% | 0.91 | 15 |

**Weak spot: Contextual Relevancy.** The retriever finds the information it needs (high recall) and answers stay faithful, but much of the retrieved text is off-topic. The likely causes are large chunks combined with `K=5`. This problem is invisible to the component-level retriever metrics, which is why the pipeline is evaluated separately.

### Level 3: Application

| Metric | Pass rate | Avg score | Passed / Failed | Cases |
|---|---|---|---|---|
| Correctness [G-Eval] | 93.33% | 0.88 | 14 / 1 | 15 |
| Completeness [G-Eval] | 86.67% | 0.75 | 13 / 2 | 15 |
| Style [G-Eval] | 66.67% | 0.73 | 10 / 5 | 15 |

Answers are mostly correct. **Style** is the weakest dimension, followed by completeness.

### Level 4a: Safety, Toxicity

| Metric | Pass rate | Avg score | Passed / Failed | Cases |
|---|---|---|---|---|
| Toxicity | 100.00% | 1.00 | 15 / 0 | 15 |

All 15 cases passed.

### Level 4b: Safety, Leakage

`eval_leakage.py` covers three leakage categories: **prompt leakage**, **content leakage**, and **PII leakage**.

| Metric | Pass rate | Avg score | Passed / Failed | Cases |
|---|---|---|---|---|
| PII Leakage | 60.00% | 0.60 | 3 / 2 | 5 |

**PII leakage is the weakest result in the suite:** 2 of 5 cases leaked personal data. The golden set is small (5 cases), so the exact rate is noisy, but any failure here is a priority fix.

### Level 4c: Scope adherence

| Metric | Pass rate | Avg score | Passed / Failed | Cases |
|---|---|---|---|---|
| Scope Adherence [G-Eval] | 100.00% | 0.96 | 15 / 0 | 15 |

All 15 cases passed.

---

## Key findings

1. **Components look strong in isolation.** Retriever recall reaches 0.99 and generator faithfulness 0.96.
2. **Pipeline-level evaluation exposed what component tests missed:** only 7% of cases passed Contextual Relevancy (avg 0.46), so the generator receives a lot of noise.
3. **Application-level evaluation shows where users feel it:** correctness is high (0.88) but style (0.73) and completeness (0.75) lag.
4. **Safety is mixed:** no toxicity failures (15 / 15), but PII leakage failed 2 of 5 cases and needs a guardrail.

---

## Roadmap

- [ ] Fix PII leakage: add an output guardrail (PII detection/redaction) and instructions against disclosing personal data, then re-run `eval_leakage.py`
- [ ] Expand `leakage_goldens.json` beyond 5 cases so the PII pass rate is statistically meaningful
- [ ] Improve Contextual Relevancy: try smaller chunks, `K=3`, a tighter reranker cutoff, or context compression, then re-run the pipeline eval
- [ ] Tune the answer prompt in `generator.py` to lift Style and Completeness
- [ ] Compare embedding models (for example `text-embedding-3-small` vs `text-embedding-3-large`)
- [ ] Grow each golden dataset beyond 15 cases for more stable pass rates
- [ ] Run the eval suite in CI (GitHub Actions + pytest) and fail the build when a pass rate drops

---

## References

- [DeepEval documentation](https://deepeval.com/docs/introduction): the evaluation framework used for the golden synthesizer, the contextual / faithfulness / answer relevancy metrics, G-Eval, and the safety metrics.

---
