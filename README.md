# FlyRank ML Internship — Hajer

**Applied Search Intelligence: Google Search Ranking & Discoverability**

## My Learning Journey

**Intern:** Hajer Mohammed Babiker

**Track:** Machine Learning

**Program:** FlyRank ML Internship

## My Learning Journey

**Intern:** Hajer Mohammed Babiker  
**Track:** Machine Learning  
**Program:** FlyRank ML Internship

This repository is my personal workspace for the
FlyRank Machine Learning internship, based on the
official starter repository.

I document my experiments, observations, results,
and learning outcomes as I progress through the program.

### Technical Skills Practiced

- Python, Pandas and NumPy
- Exploratory Data Analysis (EDA)
- Decision Tree Classification
- Feature Selection
- Model Evaluation using Precision@K
- Client-Aware Train/Test Split
- Data Leakage Awareness
- Experimental Design
- Data Visualization
- GitHub and Google Colab

### My Progress

| Notebook | Focus | Status |
|---|---|---|
| [Notebook 01](notebooks/01_first_look_and_discovery.ipynb) | Data Exploration and ML Pipeline | Completed |
| [Notebook 02](notebooks/02_your_first_readable_model.ipynb) | Decision Trees and Model Evaluation | Completed |

### Selected Findings

Using the provided anonymized dataset of 30,000
web pages from 32 clients, I conducted three
experiments in Notebook 02:

1. Decision tree depth and model complexity.
2. Feature selection and ranking performance.
3. Client-aware evaluation and generalization.

#### Model Performance

| Model | In-Sample P@50 | Held-Out P@50 |
|---|---:|---:|
| Hand-written Rule | 68% | 70% |
| Original Decision Tree | 72% | 58% |
| Modified Decision Tree | 74% | 58% |

These results are based on my recorded experimental
run and a single client-aware split.

### Key Takeaway

A more complex model is not necessarily a better
model. Strong in-sample performance does not
guarantee good generalization.

These experiments helped me understand the importance
of testing assumptions, comparing against baselines,
and evaluating models on unseen data.

[Explore my experiments in Notebook 02](notebooks/02_your_first_readable_model.ipynb)

---
