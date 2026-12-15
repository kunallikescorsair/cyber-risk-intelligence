
# Model Cards

## Model 1: Hybrid Risk Ranker

### Identification

- Version: ranker-v1
- Algorithm: Pairwise Logistic Regression
- Training findings: 13,974
- Pairwise training examples: 112,600
- Original input features: 18
- Transformed features: 46
- Selected rule-based weight: 25%
- Selected ML weight: 75%

### Intended Use

Prioritise security findings within individual
assessment engagements to assist consultant triage.

### Training Method

Pairs are sampled within each training engagement.

Equal-priority comparisons are excluded. Reversed
comparisons are included to maintain symmetry.

Logistic regression is trained using feature-vector
differences and synthetic consultant preferences.

### Model Selection

Hybrid configurations are compared on the
chronologically separated validation dataset.

Candidates must improve NDCG@10 without reducing
Precision@10 relative to the rule-based baseline.

### Held-Out Performance

| Metric | Result |
|---|---:|
| Precision@5 | 0.9091 |
| Precision@10 | 0.8909 |
| Recall@10 | 0.0986 |
| NDCG@10 | 0.8558 |
| NDCG@20 | 0.8452 |

Relative NDCG@10 improvement over baseline: 18.58%.

### Limitations

- Training labels are synthetically generated.
- Learned coefficients reflect simulated decision logic.
- The hybrid score is relative to the engagement.
- The model is not an absolute risk estimator.
- Pure ML achieved higher ranking metrics but was
  excluded from operational selection by design.

## Model 2: Review Classifier

### Identification

- Version: review-classifier-v1
- Algorithm: XGBoost
- Training findings: 13,974
- Training review prevalence: 18.95%
- Decision threshold: 0.45

### Intended Use

Identify security findings that may benefit from
additional consultant validation.

### Model Selection

Logistic Regression, Random Forest and XGBoost
are compared using validation Average Precision.

The selected threshold maximises F2 while
maintaining at least 35% validation precision.

### Held-Out Performance

| Metric | Result |
|---|---:|
| Precision | 0.3624 |
| Recall | 0.7295 |
| F1 | 0.4842 |
| F2 | 0.6066 |
| ROC-AUC | 0.7804 |
| Average Precision | 0.4808 |

### Confusion Matrix

| Outcome | Count |
|---|---:|
| True positives | 437 |
| True negatives | 1,764 |
| False positives | 769 |
| False negatives | 162 |

### Limitations

- Low precision creates additional review workload.
- The classifier misses some problematic findings.
- Output scores are not calibrated probabilities.
- The model must not suppress or approve findings.
- Real-world generalisation has not been established.

## Model 3: Evidence-Grounded RAG Assistant

### Identification

- Generation model: Qwen 2.5 3B
- Embedding model: Nomic Embed Text v1.5
- Runtime: Ollama
- Knowledge base: 12 synthetic documents
- Default retrieval count: 3

### Intended Use

Retrieve relevant security policy evidence and
support consultant interpretation.

### Assurance Controls

- Trusted document verification.
- Source identifier validation.
- Exact quotation validation.
- Canonical evidence rendering.
- Abstention support.

### Diagnostic Evaluation

| Metric | Baseline | Hardened |
|---|---:|---:|
| Overall pass rate | 80% | 100% |
| Answerable correctness | 75% | 100% |
| Correct abstention | 100% | 100% |
| Untrusted documents rejected | 0/4 | 4/4 |

### Limitations

- Only 15 unique diagnostic evaluation cases.
- Manual correctness assessment is not independent.
- Evidence verification does not establish entailment.
- Canonical passages can be incomplete or irrelevant.
- The trusted corpus itself may contain errors.
- No comprehensive security guarantee is established.

## Governance

All three components are intended for synthetic
portfolio demonstration and research.

Final decisions remain with human consultants.

No model has been certified for real-world production
deployment.
