# FlyRank ML Internship — Hajer Mohammed Babiker

**Applied Search Intelligence: Google Search Ranking & Discoverability**

## About This Repository

This repository documents my learning journey during my
Machine Learning internship at FlyRank.

It is based on the official FlyRank starter repository,
with my own experiments, observations, results, and
learning outcomes added throughout the program.

My goal is to develop practical machine learning skills,
understand model behavior, and learn how to design,
evaluate, and interpret data-driven experiments.

**Intern:** Hajer Mohammed Babiker  
**Track:** Machine Learning  
**Program:** FlyRank ML Internship  

---

## Technologies and Tools

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Google Colab
- Jupyter Notebook
- GitHub

## Technical Skills Practiced

- Exploratory Data Analysis (EDA)
- Data Preparation
- Correlation Analysis
- Supervised Machine Learning
- Decision Tree Classification
- Feature Selection
- Model Interpretability
- Baseline Comparison
- Precision@K Evaluation
- Client-Aware Train/Test Split
- Data Leakage Awareness
- Experimental Design
- Data Visualization

---

## My Learning Progress

| Notebook | Main Focus | Status |
|---|---|---|
| Notebook 01 | Data Exploration and ML Pipeline | Completed |
| Notebook 02 | Decision Trees and Model Evaluation | Completed |
| Notebook 03 | Working with the Full Data Release | Upcoming |
| Further Assignments | Applied ML Research | Upcoming |
| Capstone | End-to-End ML Project | Upcoming |

---

## Notebook 01 — First Look and Discovery

### Objective

Understand the machine learning workflow by executing
a provided pipeline on anonymized search performance data
and investigating relationships between search metrics.

### Dataset

- Approximately 30,000 web content records.
- Anonymized search performance data.
- Search volume, impressions, content age, ranking
  position, and other observable features.

### Activities

- Executed the provided machine learning pipeline.
- Explored the dataset using Pandas.
- Compared a hand-written baseline with ML models.
- Investigated relationships between search metrics.
- Interpreted the evaluation results.

### Provided Pipeline Results

| Approach | Precision@50 |
|---|---:|
| Hand-written Baseline | 24% |
| Random Forest | 74% |

The provided Random Forest model achieved approximately
3.1 times the baseline performance in the recorded
client-holdout evaluation.

### My Discovery Experiment

**Research Question**

Does excluding pages with zero impressions change the
correlation between keyword search volume and actual
search impressions?

### Results

| Indicator | Result |
|---|---:|
| Original Dataset | 30,000 |
| Filtered Dataset | 30,000 |
| Excluded Records | 0 |
| Original Correlation | 0.001 |
| Filtered Correlation | 0.001 |

The correlation remained unchanged because all pages
in the dataset already had positive impressions.

### What I Learned

- Data exploration should come before model development.
- Assumptions should be tested using actual data.
- Search volume alone showed a negligible linear
  relationship with actual impressions in this dataset.
- Understanding the dataset is important before
  interpreting experimental results.

### Limitation

The dataset contained no zero-impression pages.
Therefore, their potential influence on the correlation
could not be evaluated.

[View Notebook 01](notebooks/01_first_look_and_discovery.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HagerM12/flyrank-ml-internship-Hajer/blob/main/notebooks/01_first_look_and_discovery.ipynb)

---

## Notebook 02 — Decision Trees and Model Evaluation

### Business Problem

When thousands of web pages need to be monitored,
content teams may have limited resources to review them.

The objective is to identify pages that are most likely
to be declining and prioritize them for content review.

### Dataset

- 30,000 anonymized web pages.
- 32 unique clients.
- Binary classification target:
  - Class 0: Non-declining page.
  - Class 1: Declining page.

### Evaluation Metric

**Precision@K** measures the proportion of correctly
identified declining pages among the top K ranked pages.

For example, a Precision@50 of 0.74 means that 37 of
the first 50 ranked pages are actually declining.

### Starter Notebook Activities

- Evaluated a simple hand-written rule.
- Trained and interpreted a depth-2 decision tree.
- Compared baseline and model ranking performance.
- Explored the effects of target leakage.

The leakage demonstration showed why a feature derived
from the target should not be used as a model input.

---

### Experiment 1 — Decision Tree Depth

**Research Question**

Does increasing model complexity improve ranking
performance?

**Methodology**

I compared decision trees with maximum depths of
2, 3, and 4 while keeping the other settings unchanged.

**Results**

| Model | Precision@50 |
|---|---:|
| Hand-written Rule | 68% |
| Decision Tree — Depth 2 | 60% |
| Decision Tree — Depth 3 | 72% |
| Decision Tree — Depth 4 | 68% |

**Key Finding**

Increasing the tree depth from 2 to 3 improved
Precision@50 from 60% to 72%.

However, increasing the depth to 4 reduced
Precision@50 to 68%.

**What I Learned**

Increasing model complexity does not necessarily
lead to better performance.

A simple model may miss important patterns, while
additional complexity may introduce unnecessary
details and noise.

These results were measured in-sample and do not
establish generalization to new data.

---

### Experiment 2 — Feature Selection

**Research Question**

How does changing the input features affect model
performance and decision-making?

**Methodology**

I replaced `impressions_90d` with `engagement_rate`
while keeping the decision tree depth fixed at 3.

The remaining model settings were unchanged to
isolate the effect of changing the feature set.

**Results**

| Model | Precision@20 | Precision@50 |
|---|---:|---:|
| Hand-written Rule | 90% | 68% |
| Original Tree | 70% | 72% |
| Modified Tree | 85% | 74% |

**Key Findings**

- Precision@20 increased from 70% to 85%.
- Precision@50 increased from 72% to 74%.
- The root feature changed from `impressions_90d`
  to `avg_position`.
- The newly introduced `engagement_rate` feature
  was not selected for any decision split.

**What I Learned**

Different features can help a model learn different
patterns.

Adding more information does not necessarily improve
predictions.

The observed improvement cannot be directly attributed
to engagement rate because the tree did not use it.

Keeping the other settings unchanged helps isolate
the impact of feature substitution.

---

### Experiment 3 — Client-Aware Train/Test Split

**Research Question**

Do the improvements observed during in-sample
evaluation generalize to unseen clients?

**Methodology**

I used `GroupShuffleSplit` from Scikit-learn to
separate the dataset based on client IDs instead
of individual pages.

| Indicator | Result |
|---|---:|
| Total Clients | 32 |
| Training Clients | 25 |
| Testing Clients | 7 |
| Training Pages | 23,837 |
| Testing Pages | 6,163 |
| Client Overlap | 0 |

Both decision trees were trained using only the
training dataset.

All three approaches were evaluated on the same
held-out test observations.

**Held-Out Results**

| Model | Precision@20 | Precision@50 |
|---|---:|---:|
| Hand-written Rule | 80% | 70% |
| Original Tree | 55% | 58% |
| Modified Tree | 70% | 58% |

### In-Sample vs. Held-Out Performance

| Model | In-Sample P@50 | Held-Out P@50 |
|---|---:|---:|
| Hand-written Rule | 68% | 70% |
| Original Tree | 72% | 58% |
| Modified Tree | 74% | 58% |

**Key Finding**

The modified decision tree achieved the highest
in-sample Precision@50.

However, the simple hand-written rule outperformed
both decision trees on the held-out clients.

**What I Learned**

A random row-based split may allow pages from the
same client to appear in both training and testing.

This could lead to an overly optimistic evaluation.

A client-aware split provides a more realistic
assessment of performance on unseen clients.

One possible explanation for the results is that
the hand-written rule relies on more general
indicators, while the decision trees may have
learned patterns specific to the training clients.

Further investigation is required to confirm
this explanation.

---

## Overall Learning Outcomes

Through these experiments, I developed a better
understanding of:

- Model complexity and interpretability.
- Controlled experimental design.
- The importance of relevant input features.
- Baseline comparison.
- Training and testing separation.
- Model generalization.
- Data leakage and evaluation reliability.
- Evidence-based model selection.

### My Main Takeaway

More complexity does not necessarily mean better
performance.

Strong in-sample performance does not guarantee
good generalization.

Machine learning is not only about training models,
but also about asking the right questions, testing
assumptions, interpreting results, and understanding
model limitations.

### Limitations

- The first two experiments used in-sample evaluation.
- Only one client-aware train/test split was evaluated.
- Earlier experiments explored model configurations
  using the entire dataset.
- Tied prediction scores may affect Precision@K.
- The results are directional and do not establish
  production readiness.

The baseline and model configurations in Notebook 01
and Notebook 02 are different. Their results should
not be treated as directly comparable experiments.

### Future Work

- Group-based cross-validation.
- Hyperparameter tuning using training data only.
- Feature importance analysis.
- Feature leakage investigation.
- Evaluation on an independent dataset.

[View Notebook 02](notebooks/02_your_first_readable_model.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HagerM12/flyrank-ml-internship-Hajer/blob/main/notebooks/02_your_first_readable_model.ipynb)

---

# Original FlyRank Program Documentation

The following sections describe the official starter
repository, technical resources, and internship workflow
provided by FlyRank.

Everything in the starter repository runs on a small
anonymized slice of real FlyRank search data.

For setup instructions and repository guidance:

- [SETUP.md](SETUP.md)
- [GUIDE.md](GUIDE.md)

## Quickstart

Open the notebooks in Google Colab and run all cells.

### Week 1 — First Look and Discovery

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HagerM12/flyrank-ml-internship-Hajer/blob/main/notebooks/01_first_look_and_discovery.ipynb?flush_cache=true)

### Week 2 — Your First Readable Model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HagerM12/flyrank-ml-internship-Hajer/blob/main/notebooks/02_your_first_readable_model.ipynb?flush_cache=true)

### Weeks 3+ — Working with the Full Release

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HagerM12/flyrank-ml-internship-Hajer/blob/main/notebooks/03_working_with_the_full_release.ipynb?flush_cache=true)

The full release contains approximately 79 million
rows and is accessed through DuckDB.

Dataset:
[FlyRank/internship-warehouse](https://huggingface.co/datasets/FlyRank/internship-warehouse)

Access is subject to the dataset's access requirements
and data-use terms.

---

## Internship Assignments

| Week | Card | Assignment Notebook | Open |
|---|---|---|---|
| 1 | ML-02 | Research Question | [Notebook](work/notebooks/w01_research_question.ipynb) |
| 2 | ML-03 | ML Task Framing | [Notebook](work/notebooks/w02_ml_task_framing.ipynb) |
| 3 | ML-04 | Data Contract | [Notebook](work/notebooks/w03_data_contract.ipynb) |
| 3 | ML-05 | Feature Leakage Check | [Notebook](work/notebooks/w03_feature_leakage_check.ipynb) |
| 4 | ML-06 | Signal Audit | [Notebook](work/notebooks/w04_signal_audit.ipynb) |
| 4 | ML-07 | Baseline Score | [Notebook](work/notebooks/w04_baseline_score.ipynb) |
| 5 | ML-08 | Model Development | [Notebook](work/notebooks/w05_model.ipynb) |
| 6 | ML-09 | Validation Audit | [Notebook](work/notebooks/w06_validation_audit.ipynb) |
| 7 | ML-10 | Action Playbook | [Notebook](work/notebooks/w07_action_playbook.ipynb) |
| 8 | ML-11 | Capstone | [Notebook](work/notebooks/capstone.ipynb) |

The assignment notebooks are provided by FlyRank.
Each notebook is completed and updated as the
internship progresses.

---

## Repository Structure

| Path | Description |
|---|---|
| `notebooks/` | Starter notebooks and learning experiments |
| `scripts/` | Provided reference machine learning pipeline |
| `data/raw/` | Anonymized starter dataset |
| `outputs/` | Example model reports and charts |
| `work/` | Internship assignments and capstone |
| `docs/` | Technical documentation and data dictionary |
| `skills/` | AI assistant instruction library |

## Running Locally

```bash
git clone https://github.com/HagerM12/flyrank-ml-internship-Hajer.git

cd flyrank-ml-internship-Hajer

pip install -r requirements.txt

python scripts/run_all.py
```

The provided pipeline writes its results to `outputs/`.

---

## Reference Machine Learning Pipeline

The official FlyRank pipeline includes:

```text
01_prepare_features.py
02_baseline_score.py
03_train_model.py
04_evaluate_and_export.py
05_build_pdf_report.py
```

The workflow covers:

```text
Problem Framing
       |
Data Preparation
       |
Baseline Evaluation
       |
Model Training
       |
Client-Holdout Validation
       |
Explainable Recommendations
```

The reference pipeline includes Logistic Regression,
Decision Tree, and Random Forest classifiers.

---

## Technical Documentation

- [ML Core Foundation Framework](docs/ml-core-foundation-framework.md)
- [Dataset and Lane Guide](docs/ml-intern-dataset-and-lane-guide.md)
- [Free Tooling Guide](docs/intern-free-tooling-guide.md)
- [Data Dictionary](docs/data-dictionary.md)
- [AI Assistant Skills](skills/README.md)

---

## Data Safety and Responsible AI

This repository follows the data-use guidelines
provided by FlyRank.

- Only approved anonymized data is used.
- No private client names, domains, URLs, titles,
  or keywords are included.
- Raw private client data must not be committed.
- Client data must not be shared with unauthorized
  third-party tools.
- Results are presented as observed experimental
  findings and decision-support insights.

See [DATA_USE.md](DATA_USE.md) for the official
data-use policy.

---

## Acknowledgments

This learning repository is based on the official
FlyRank Machine Learning Internship starter repository.

Credit goes to FlyRank and the internship track leads
for providing the datasets, reference pipeline,
starter notebooks, and learning resources.

[Official FlyRank Starter Repository](https://github.com/flyrank-bih/flyrank-ml-internship-starter)

My personal contributions consist of the experiments,
analysis, observations, and learning reflections
documented in this repository.

## License

Code is provided under the MIT License.
Data usage is governed by the FlyRank data-use terms.

See [LICENSE](LICENSE) and [DATA_USE.md](DATA_USE.md).

---

*This repository is an ongoing record of my machine
learning internship and professional development.*
