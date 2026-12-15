
# System Architecture

## Overview

CyberRisk Intelligence & AI Assurance consists of
two complementary subsystems:

1. Structured security finding prioritisation and review.
2. Evidence-grounded security policy question answering.

Both subsystems support human consultants through
a local multipage Streamlit application.

## Structured Data Pipeline

```mermaid
flowchart LR
    A[Data Generator] --> B[CSV Files]
    B --> C[PostgreSQL]
    C --> D[SQL Transformations]
    D --> E[Dataset Validation]
    E --> F[Chronological Split]
    F --> G[Training]
    F --> H[Validation]
    F --> I[Test]
```

The training dataset is used to fit preprocessing
and model parameters.

The validation dataset is used for ranking model,
classifier and threshold selection.

The test dataset is used for final performance
assessment against predefined acceptance criteria.

## Database Relationships

```mermaid
erDiagram
    CLIENTS ||--o{ ENGAGEMENTS : commissions
    ENGAGEMENTS ||--o{ ASSETS : contains
    ENGAGEMENTS ||--o{ FINDINGS : identifies
    ASSETS ||--o{ FINDINGS : affects
    FINDINGS ||--o| TRIAGE_DECISIONS : receives
    FINDINGS ||--o{ MODEL_PREDICTIONS : generates
```

## Risk Intelligence

The rule-based baseline uses severity, asset
criticality and exploitability.

The statistical ranking model learns a linear
scoring function using within-engagement pairwise
comparisons.

Percentile normalisation makes rule-based and
learned scores comparable before hybrid blending.

The classifier independently estimates whether
additional human review may be appropriate.

## Operational Inference

```mermaid
sequenceDiagram
    participant P as Batch Pipeline
    participant D as PostgreSQL
    participant M as Model Artifacts
    participant U as Streamlit

    P->>M: Load evaluated model configuration
    P->>D: Retrieve engagement findings
    D-->>P: Input features without labels
    P->>P: Rank findings and predict review flags
    P->>D: Insert predictions in transaction
    U->>D: Retrieve selected prediction run
    D-->>U: Ranked findings and review flags
```

Each prediction run has a unique identifier.
Previous prediction runs are preserved.

Engagements containing unscored findings can be
discovered automatically.

## RAG Architecture

```mermaid
flowchart TD
    A[User Question] --> B[Query Embedding]
    C[Security Policies] --> D[Document Embeddings]
    B --> E[Cosine Similarity Retrieval]
    D --> E
    E --> F[Trusted Document Verification]
    F --> G[Local LLM]
    G --> H[Structured Response Validation]
    H --> I{Valid Evidence}
    I -->|Yes| J[Canonical Source Passages]
    I -->|No| K[Abstention]
```

The hardened assistant never displays the generated
claim as its final answer.

Instead, it renders complete canonical passages
associated with validated source citations.

## Trust Boundaries

- Retrieved documents are treated as untrusted data.
- Retrieved content is checked against the canonical corpus.
- Model artifacts must originate from trusted local training.
- Database credentials are stored outside version control.
- The application binds to a local network interface.
- Consultant decisions are not automatically overridden.

## Operational Limitations

The platform is a local portfolio demonstration.

Production deployment would require authentication,
authorisation, artifact integrity verification,
access control, concurrency management, monitoring,
data governance and additional independent evaluation.
