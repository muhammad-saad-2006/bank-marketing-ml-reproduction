# AGENTS.md — Bank Marketing Research Reproduction

## 1. Project Overview

This is an individual university project for AIC354 — Machine Learning Fundamentals.

The objective is to reproduce and experimentally validate the research paper:

"Data-Driven Decision-Making for Bank Target Marketing Using Supervised Learning Classifiers on Imbalanced Big Data" (2024).

The final submission must follow the professor's Assignment 5 requirements.

## 2. Technology

- Python for implementation.
- uv for environment and dependency management.
- Jupyter Notebook for experiments and final submission.
- pandas and NumPy for data processing.
- scikit-learn for machine learning.
- imbalanced-learn for sampling techniques.
- XGBoost for boosting experiments.
- Matplotlib and Seaborn for visualization.
- joblib for saving trained models.

Never use pip. Use `uv add`, `uv sync` and `uv run`.

## 3. Project Structure

- `data/raw/`: Original dataset.
- `docs/`: Research paper and research specification.
- `notebooks/`: Main executable Jupyter notebook.
- `src/`: Reusable Python implementation.
- `artifacts/`: Trained models and preprocessing pipelines.
- `results/`: Experiment metrics, tables and figures.

Do not create unnecessary folders, notebooks or documentation files.

## 4. Research Integrity

- Follow the original research paper and approved implementation protocol.
- Never invent feature mappings, binning boundaries, parameters or experimental results.
- Clearly distinguish published results from our reproduced results.
- Record any assumptions, missing information and deviations.
- Cite the relevant paper page, table or figure when documenting methodology.
- Keep the original dataset and research paper unchanged.

## 5. Machine Learning Rules

- Prevent data leakage during preprocessing, splitting and sampling.
- Fit transformations using training data only.
- Apply sampling only to
