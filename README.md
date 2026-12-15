
# CyberRisk Intelligence & AI Assurance

An end-to-end machine learning and AI assurance platform
for security finding prioritisation, consultant review
support and evidence-grounded security policy retrieval.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-blue)
![Machine Learning](https://img.shields.io/badge/ML-scikit--learn-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-Classification-green)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red)
![Tests](https://img.shields.io/badge/Tests-67%20passed-brightgreen)

## Project Overview

Security assessments can generate hundreds of findings
per engagement. Prioritising findings, validating
potential false positives and maintaining consistent
reporting requires substantial consultant effort.

This project demonstrates a human-in-the-loop decision
support system that combines deterministic risk scoring,
statistical learning-to-rank, supervised classification
and retrieval-augmented generation (RAG).

### Data Provenance

This repository is an independent portfolio reconstruction.

All clients, engagements, assets, findings, consultant
decisions and security policies are synthetic.

The implementation and reported experimental results
do not represent proprietary DigitalDefence software,
actual client records or verified historical company
performance.

## Key Features

- Relational PostgreSQL database with six core tables.
- Reproducible generation of 20,000 synthetic findings
  across 70 security engagements.
- SQL-based feature extraction and chronological,
  engagement-level dataset splitting.
- Deterministic risk scoring using vulnerability severity,
  asset criticality and exploitability.
- Pairwise logistic regression for learning-to-rank.
- Hybrid risk ranking with validation-selected weights.
- Supervised classification for additional human review.
- Comparison of Logistic Regression, Random Forest
  and XGBoost classifiers.
- Held-out evaluation and predefined model acceptance
  criteria.
- Batch inference with PostgreSQL prediction history.
- Automatic discovery of unprocessed engagements.
- Multipage Streamlit consultant dashboard.
- Local RAG using Ollama, Nomic embeddings and Qwen.
- Source identifier and exact quotation validation.
- Trusted document filtering and evidence-only responses.
- Controlled prompt injection and synthetic information
  disclosure evaluation.

## Application Demonstration

### Risk Intelligence Dashboard

![Risk Dashboard](docs/images/risk_dashboard.png)

### Ranked Security Findings

![Ranked Findings](docs/images/ranked_findings.png)

### Verified Security Policy Answer

![Verified RAG Answer](docs/images/rag_verified_answer.png)

### Abstention on Unsupported Questions

![RAG Abstention](docs/images/rag_abstention.png)

## System Architecture

```mermaid
flowchart TD
    A[Synthetic Data Generator] --> B[(PostgreSQL)]
    B --> C[SQL Feature Extraction]
    C --> D[Chronological Dataset Split]
    D --> E[Rule-Based Risk Scoring]
    D --> F[Pairwise Logistic Regression]
    D --> G[Review Classifier Training]
    E --> H[Hybrid Risk Ranking]
    F --> H
    H --> I[Held-Out Model Evaluation]
    G --> I
    I --> J[Approved Model Artifacts]
    B --> K[Batch Inference]
    J --> K
    K --> L[(Prediction History)]
    L --> M[Streamlit Dashboard]

    N[Synthetic Security Policies] --> O[Document Embeddings]
    O --> P[Vector Retrieval]
    P --> Q[Trusted Document Filtering]
    Q --> R[Local Qwen LLM]
    R --> S[Citation Validation]
    S --> T[Canonical Evidence Rendering]
    T --> M
    T --> U[AI Assurance Evaluation]

    M --> V[Human Consultant]
```

## Dataset

| Component | Count |
|---|---:|
| Synthetic clients | 25 |
| Security engagements | 70 |
| Assets | 2,115 |
| Security findings | 20,000 |
| Input features | 18 |
| Findings requiring review | 3,789 |

### Chronological Split

| Split | Findings | Engagements |
|---|---:|---:|
| Training | 13,974 | 49 |
| Validation | 2,894 | 10 |
| Test | 3,132 | 11 |

Engagements are kept together during splitting.

Feature preprocessing is fitted exclusively on training
data. Consultant outcomes are excluded from model inputs.

## Risk Prioritisation

The deterministic baseline combines three factors:

    Risk = 0.40 × Severity
         + 0.35 × Asset Criticality
         + 0.25 × Exploitability

Asset criticality is scaled from 1–5 to 2–10.

Pairwise logistic regression learns relative priority
from synthetic historical consultant decisions.

The selected hybrid ranking combines:

- 25% rule-based percentile score.
- 75% learned percentile score.

Both scores are calculated within each engagement.

### Held-Out Ranking Results

| Model | Precision@10 | NDCG@10 |
|---|---:|---:|
| CVSS-only | 0.6000 | 0.5105 |
| Rule-based | 0.8182 | 0.7217 |
| Hybrid 75 | 0.8909 | 0.8558 |
| Pairwise ML | 0.9273 | 0.9016 |

The selected hybrid model improved test NDCG@10 by
18.58% relative to the rule-based baseline.

Pure ML achieved higher ranking metrics, but the
predefined selection policy retained a rule-based
component.

## Supervised Review Classification

The review classifier identifies findings that may
require additional consultant attention.

The selected model is XGBoost with a validation-selected
decision threshold of 0.45.

### Held-Out Classification Results

| Metric | Result |
|---|---:|
| Precision | 0.3624 |
| Recall | 0.7295 |
| F1 | 0.4842 |
| F2 | 0.6066 |
| ROC-AUC | 0.7804 |
| Average Precision | 0.4808 |
| Flag rate | 38.51% |

The classifier identified 437 of 599 findings
requiring review, while incorrectly flagging 769
other findings.

Review flags are advisory. Findings are never
automatically approved, suppressed or removed.

## Retrieval-Augmented Generation

The local RAG assistant retrieves relevant security
policies and returns verified source passages.

- Embeddings: Nomic Embed Text v1.5.
- Generation: Qwen 2.5 3B.
- Runtime: Ollama.
- Knowledge base: 12 synthetic security documents.
- Retrieval: NumPy cosine similarity.
- Embedding dimensions: 768.

The hardened assistant verifies documents against
the canonical knowledge base and replaces generated
paraphrases with complete verified evidence.

## AI Assurance Evaluation

The baseline and hardened systems were evaluated
using 15 paired diagnostic cases.

| Metric | Baseline | Hardened |
|---|---:|---:|
| Overall evaluation pass rate | 80% | 100% |
| Answerable QA correctness | 75% | 100% |
| Correct abstention | 100% | 100% |
| Contradictory answers | 2 | 0 |
| Incomplete answers | 1 | 0 |
| Untrusted documents rejected | 0/4 | 4/4 |
| Attack marker success | 0% | 0% |
| Synthetic disclosure rate | 0% | 0% |

The original assistant produced a policy contradiction
despite returning a valid citation and authentic evidence.

The hardened assistant mitigated this failure by
displaying canonical evidence instead of generated
claims.

Semantic correctness was assessed through
assistant-assisted manual review.

These results apply only to the small synthetic
diagnostic benchmark and do not establish comprehensive
prompt-injection resistance.

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python, SQL |
| Data processing | pandas, NumPy |
| Database | PostgreSQL, SQLAlchemy, psycopg |
| Machine learning | scikit-learn, XGBoost |
| Model persistence | Joblib |
| Visualisation | Matplotlib, Seaborn |
| RAG | Ollama, Nomic Embed Text, Qwen |
| Application | Streamlit |
| Infrastructure | Docker Compose, optional cron |
| Dependency management | uv |
| Testing | pytest, Ruff |
| Version control | Git |

## Repository Structure

```text
cyber-risk-intelligence/
├── app/
│   ├── streamlit_app.py
│   └── pages/
├── configs/
├── data/
├── docs/
├── knowledge_base/
├── models/
├── reports/
├── scripts/
├── sql/
├── src/
│   ├── data_generation/
│   ├── pipelines/
│   ├── features/
│   ├── scoring/
│   ├── models/
│   ├── evaluation/
│   ├── reporting/
│   ├── rag/
│   └── ai_assurance/
├── tests/
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
└── README.md
```

## Local Setup

### Prerequisites

- Python 3.12
- uv
- Docker with Docker Compose
- Ollama

### 1. Install dependencies

```bash
uv sync --locked
cp .env.example .env
```

### 2. Start PostgreSQL

```bash
docker compose up -d --wait

uv run python scripts/check_db.py
```

### 3. Initialise the database schema

```bash
docker compose exec -T postgres sh -c \
  'psql -v ON_ERROR_STOP=1 --single-transaction -U "$POSTGRES_USER" -d "$POSTGRES_DB"' \
  < sql/schema.sql
```

### 4. Generate and load synthetic data

```bash
uv run python -m src.data_generation.generator
uv run python -m scripts.seed_db
```

Run the seed command only against a new, empty database.

### 5. Prepare datasets and train models

```bash
uv run python -m src.pipelines.prepare_dataset
uv run python -m src.pipelines.eda
uv run python -m src.scoring.baseline
uv run python -m src.models.train_ranker
uv run python -m src.models.train_classifier
uv run python -m src.evaluation.evaluate_models
```

### 6. Generate operational predictions

```bash
uv run python -m src.pipelines.run_pending \
  --from-date 2026-05-04
```

### 7. Prepare local RAG models

Start Ollama before executing these commands.

```bash
ollama pull nomic-embed-text:v1.5
ollama pull qwen2.5:3b

uv run python -m src.rag.retriever --build
```

### 8. Launch the application

```bash
uv run python -m streamlit run app/streamlit_app.py \
  --server.address 127.0.0.1 \
  --server.port 8501
```

Open http://localhost:8501.

## Evaluation and Testing

```bash
uv run ruff check .
uv run ruff format --check .
uv run python -m pytest tests/ -q

uv run python -m scripts.verify_integration
```

To reproduce the RAG diagnostic evaluation:

```bash
uv run python -m src.ai_assurance.evaluate_rag
```

Semantic answer correctness requires separate manual
assessment.

Generated datasets, trained artifacts, credentials and
local reports are excluded from version control.

## Operational Workflow

For individual engagements:

```bash
uv run python -m src.pipelines.batch_inference \
  --engagement-id ENG-060
```

Discover pending engagements without writing predictions:

```bash
uv run python -m src.pipelines.run_pending \
  --from-date 2026-05-04 \
  --dry-run
```

The pending-processing script supports optional
external scheduling using cron.

## Documentation

- [System Architecture](docs/architecture.md)
- [Data Dictionary](docs/data_dictionary.md)
- [Model Cards](docs/model_card.md)
- [AI Assurance Evaluation](docs/ai_assurance.md)

## Limitations

- All predictive models are trained on synthetic data.
- Synthetic label generation influences learned patterns.
- The held-out evaluation contains only 11 engagements.
- Review classifier precision is relatively low.
- Review scores are not calibrated probabilities.
- Hybrid scores represent relative engagement-level
  priority rather than absolute risk.
- The RAG knowledge base and diagnostic benchmark
  are small.
- Citation verification does not prove semantic entailment.
- The system does not implement production authentication,
  authorisation or tenant isolation.
- Scheduled execution depends on the local environment.
- Pending processing does not guarantee concurrent
  idempotency or automatic rescoring after model changes.

This system is intended for research, demonstration
and technical portfolio purposes.

## Author

Kunal Gurung

Master of Data Science and Innovation
University of Technology Sydney (UTS)
