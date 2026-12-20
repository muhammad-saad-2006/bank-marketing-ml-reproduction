# Bank Marketing Classification Under Class Imbalance

**Student:** Muhammad Saad  
**Registration Number:** FA24-BCS-076  
**Project Type:** Individual Project  
**Course:** AIC354 — Machine Learning Fundamentals

---

## 1. Project Overview

This project reproduces and evaluates the research paper **"Data-Driven Decision-Making for Bank Target Marketing Using Supervised Learning Classifiers on Imbalanced Big Data."**

The study investigates whether machine learning classifiers can predict if a customer will subscribe to a term deposit following a Portuguese bank's telephone marketing campaign.

The main challenge is class imbalance: most customers do not subscribe, while a relatively small number do.

The project implements eleven classifier experiments to investigate the effect of different machine learning algorithms and sampling techniques on identifying subscribers.

The experiments include six unsampled classifiers and five XGBoost models using different sampling methods.

All eleven models are evaluated on the same untouched test dataset.

**Main finding:** Random Over-Sampling (ROS) combined with XGBoost achieved the highest subscriber F1-score of 0.5375 in our experiments. Random Under-Sampling achieved the highest recall, while SMOTE achieved the highest ROC AUC.

This project is a research reproduction with documented assumptions and methodological differences. It does not claim to reproduce every undocumented detail of the authors' original implementation exactly.

## 2. Research Paper

**Original Paper:**

Fahim Nasir, Abdulghani Ali Ahmed, Mehmet Sabir Kiraz, Iryna Yevseyeva, and Mubarak Saif (2024).

"Data-Driven Decision-Making for Bank Target Marketing Using Supervised Learning Classifiers on Imbalanced Big Data."

_Computers, Materials & Continua_, Volume 81, Issue 1, Pages 1703–1728.

**DOI:** https://doi.org/10.32604/cmc.2024.055192

The original paper is included in `docs/research_paper.pdf`.

The article states a Creative Commons Attribution 4.0 International (CC BY 4.0) licence. Attribution is retained in this project.

**Research specification:** `docs/research_specification.md` contains the paper analysis, assignment requirements, preprocessing decisions, model configurations, experimental protocol and documented deviations.

## 3. Research Objectives

The main objectives are:

1. Understand the Bank Marketing dataset through exploratory data analysis.
2. Examine the imbalance between customers who subscribe and those who do not.
3. Apply the paper's feature engineering and encoding methodology, documenting missing details as reconstructed assumptions.
4. Implement and compare six unsampled machine learning classifiers.
5. Investigate five sampling methods using XGBoost.
6. Perform Grid Search and Random Search for Random Forest configurations.
7. Evaluate all eleven models using the same original test observations.
8. Compare the experimental results with the published research paper and explain differences.

## 4. Dataset

**Dataset:** Bank Marketing — `bank-full.csv`  
**Source:** UCI Machine Learning Repository  
**UCI Dataset ID:** 222  
**Dataset DOI:** https://doi.org/10.24432/C5K306  
**Official Dataset Page:** https://archive.ics.uci.edu/dataset/222/bank

The dataset contains information about customers contacted during a Portuguese bank's telephone marketing campaigns.

It contains:

- 45,211 observations.
- 16 input features.
- 1 target variable (`y`).
- 17 columns in total.

### Target Variable

The target variable `y` indicates whether the customer subscribed to a term deposit.

| Target    | Meaning           |    Records | Percentage |
| --------- | ----------------- | ---------: | ---------: |
| no        | Did not subscribe |     39,922 |     88.30% |
| yes       | Subscribed        |      5,289 |     11.70% |
| **Total** |                   | **45,211** |   **100%** |

The dataset is imbalanced because the number of non-subscribers is much greater than the number of subscribers.

The dataset contains no missing values or duplicate whole rows. Literal `unknown` values are retained as categorical values rather than treated as missing data.

### Dataset Location

Place the original dataset at:

`data/raw/bank-full.csv`

The notebook checks the dataset's structure, column names, data types, numeric ranges and SHA-256 hash before processing it.

**Expected SHA-256:**

`d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`

The original dataset must not be modified.

## 5. Project Architecture

The project uses one main Jupyter notebook and one reusable Python preprocessing module.

The notebook contains the complete experimental workflow, while `src/preprocessing.py` separates the preprocessing logic because it is reused by all eleven model pipelines.

### Repository Structure

```text
bank-marketing-ml-reproduction/
│
├── AGENTS.md
├── README.md
├── pyproject.toml
├── uv.lock
│
├── data/
│   └── raw/
│       └── bank-full.csv
│
├── docs/
│   ├── research_paper.pdf
│   └── research_specification.md
│
├── notebooks/
│   └── bank_marketing_reproduction.ipynb
│
├── src/
│   └── preprocessing.py
│
├── results/
│   ├── final_evaluation.csv
│   ├── paper_comparison.csv
│   ├── grid_search_cv.csv
│   ├── random_search_cv.csv
│   ├── confusion_matrices.png
│   └── roc_curves.png
│
└── submission/
    ├── final_report.docx
    ├── final_report.pdf
    ├── presentation.pptx
    └── presentation.pdf
```

The `submission/` directory contains the final academic documents when generated.

### Main Components

| File                                          | Responsibility                                             |
| --------------------------------------------- | ---------------------------------------------------------- |
| `AGENTS.md`                                   | Project development guidelines and coding instructions     |
| `README.md`                                   | Project overview, setup instructions and results           |
| `docs/research_paper.pdf`                     | Original research paper                                    |
| `docs/research_specification.md`              | Research methodology and approved implementation decisions |
| `notebooks/bank_marketing_reproduction.ipynb` | Complete executable experimental workflow                  |
| `src/preprocessing.py`                        | Reusable feature preprocessing transformer                 |
| `results/`                                    | Experimental results, comparisons and visualizations       |
| `submission/`                                 | Final report and presentation                              |

**Why only one Python module in `src/`?**

The preprocessing transformer is separated because all eleven models reuse it inside their machine learning pipelines. Dataset exploration, model definitions, sampling experiments, searches, evaluation and visualization remain in the notebook so the complete workflow can be followed and executed in one place.

Additional Python modules are not necessary for this project's current scope.

## 6. Technologies and Tools

| Technology         | Purpose                                           |
| ------------------ | ------------------------------------------------- |
| Python 3.13.1      | Main programming language                         |
| Jupyter Notebook   | Experimental workflow                             |
| pandas             | Dataset loading and manipulation                  |
| NumPy              | Numerical operations                              |
| scikit-learn       | Machine learning models, pipelines and searches   |
| imbalanced-learn   | Sampling techniques                               |
| XGBoost            | Gradient boosting classifier                      |
| Matplotlib         | Data visualization                                |
| Joblib             | Parallel execution during hyperparameter searches |
| uv                 | Python environment and dependency management      |
| Visual Studio Code | Development environment                           |
| Git and GitHub     | Version control and project hosting               |

### Recorded Software Versions

The completed experimental run used:

| Package          | Version |
| ---------------- | ------- |
| Python           | 3.13.1  |
| NumPy            | 2.5.5   |
| pandas           | 3.1.2   |
| scikit-learn     | 1.10.0  |
| imbalanced-learn | 0.14.2  |
| XGBoost          | 3.4.1   |
| Matplotlib       | 3.11.2  |

The exact dependencies are recorded in `pyproject.toml` and `uv.lock`.

### Hardware

The experiments were executed on:

- Processor: Intel Core i5-8365U.
- RAM: 16 GB.
- GPU: No dedicated GPU.
- Operating System: Windows.

The complete experimental notebook took approximately 26 minutes and 51 seconds to execute on this machine. Execution times may vary on other systems.

## 7. Environment Setup and Installation

This project uses **uv** for environment and dependency management.

Do not use pip to install the project dependencies.

### Step 1 — Install uv

Open Windows PowerShell.

Official installation instructions:

https://docs.astral.sh/uv/getting-started/installation/

The official Windows standalone installation command is:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen PowerShell after installation if the `uv` command is not recognized.

Verify installation:

```powershell
uv --version
```

### Step 2 — Clone the Repository

```powershell
git clone https://github.com/muhammad-saad-2006/bank-marketing-ml-reproduction.git
```

Open the project directory:

```powershell
cd bank-marketing-ml-reproduction
```

### Step 3 — Synchronize Dependencies

The project already includes `pyproject.toml` and `uv.lock`.

Run:

```powershell
uv sync --locked --python 3.13.1
```

This creates the project's virtual environment and synchronizes the dependencies using the existing lockfile.

Verify the Python version:

```powershell
uv run --no-sync python --version
```

Expected:

```text
Python 3.13.1
```

### Step 4 — Verify the Dataset

Make sure the original dataset is present at:

```text
data/raw/bank-full.csv
```

The notebook verifies the file and its SHA-256 hash before processing.

### Step 5 — Open the Project in VS Code

Open the repository:

```powershell
code .
```

Open:

```text
notebooks/bank_marketing_reproduction.ipynb
```

Make sure the Python and Jupyter extensions are available in VS Code.

Select the project kernel:

```text
.venv\Scripts\python.exe
```

Restart the kernel and select **Run All** to execute the notebook from beginning to end.

**Important:** The complete notebook includes both Random Forest hyperparameter searches. Allow time for these experiments to finish. Running the notebook again regenerates the experimental outputs and may overwrite the saved results.

## 8. Data Preprocessing and Feature Engineering

The original dataset contains both categorical and numerical features.

The paper describes binning selected numerical variables and assigning numerical codes to categories. However, it does not provide a complete encoding dictionary or all implementation details.

Therefore, this project uses a documented reconstruction based on the paper's Table 6, Figure 7 and observed raw dataset values.

### Target Encoding

The target variable is encoded separately:

| Original Value | Encoded Value |
| -------------- | ------------: |
| no             |             0 |
| yes            |             1 |

The target variable is never included among the input predictors.

### Categorical Encoding

| Feature                       | Approved Mapping                                                                                                                                             |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Job                           | Blue-collar, technician, housemaid, services = 0; entrepreneur, self-employed = 1; student, unemployed = 2; retired = 3; unknown = 4; management, admin. = 5 |
| Marital                       | Divorced = 0; married = 1; single = 2                                                                                                                        |
| Education                     | Primary = 0; secondary = 1; tertiary = 2; unknown = 3                                                                                                        |
| Default, housing, loan        | no = 0; yes = 1                                                                                                                                              |
| Contact                       | Cellular = 0; telephone = 1; unknown = 2                                                                                                                     |
| Previous outcome (`poutcome`) | Failure = 0; other = 1; success = 2; unknown = 3                                                                                                             |
| Month                         | August–October = 0; November–January = 1; February–April = 2; May–July = 3                                                                                   |

### Numerical Binning

| Feature  | Intervals and Codes                                                             |
| -------- | ------------------------------------------------------------------------------- |
| Age      | 18–29 = 0; 30–39 = 1; 40–49 = 2; 50–59 = 3; 60+ = 4                             |
| Balance  | ≤0 = 0; 1–1000 = 1; 1001–10000 = 3; 10001–25000 = 2; 25001+ = 4                 |
| Day      | 1–7 = 0; 8–14 = 1; 15–21 = 2; 22–28 = 3; 29–31 = 4                              |
| Duration | 0–120 seconds = 0; 121–240 = 1; 241–360 = 2; 361–480 = 3; 481–600 = 4; 601+ = 5 |
| Campaign | 1–5 = 0; 6–10 = 1; 11–15 = 2; 16–20 = 3; 21–25 = 4; 26+ = 5                     |
| Pdays    | -1 = 4; 1–100 = 0; 101–200 = 1; 201–300 = 2; 301+ = 3                           |
| Previous | 0 = 0; 1–50 = 1; 51–100 = 2; 101–150 = 3; 151–200 = 4; 201–275 = 5              |

These are the approved project mappings. Some are reconstructed assumptions because the paper does not specify all category groupings, interval endpoints or numerical codes.

For duration, the chronological mapping differs from three of the five examples shown in Figure 7. This difference is documented rather than hidden.

The preprocessing transformer:

- Checks the original input columns.
- Converts categorical labels into approved numerical codes.
- Assigns numerical values to the approved intervals.
- Rejects missing or unmapped values.
- Preserves the original row indices.
- Returns the sixteen engineered predictors in the approved order.
- Produces `float64` feature values.

The transformer is compatible with scikit-learn pipelines and cross-validation.

## 9. Train/Test Split

The dataset is divided into training and testing portions using a 70:30 split.

Configuration:

```python
train_test_split(
    data.index,
    test_size=0.30,
    shuffle=True,
    stratify=None,
    random_state=100
)
```

The project uses the same original test observations for all eleven models.

### Split Distribution

| Dataset      |  Total |     No |   Yes |
| ------------ | -----: | -----: | ----: |
| Training     | 31,647 | 27,937 | 3,710 |
| Testing      | 13,564 | 11,985 | 1,579 |
| Full Dataset | 45,211 | 39,922 | 5,289 |

The original test data remain untouched during preprocessing fitting, sampling and hyperparameter selection.

All sampling methods are applied only to training observations.

The two Random Forest searches use five-fold stratified cross-validation on the training partition.

## 10. Experimental Methodology

Eleven classifier experiments were implemented.

### A. Six Unsampled Classifiers

**1. Decision Tree**

- Criterion: Gini.
- Maximum depth: 3.
- Random state: 25.

**2. Random Forest**

- Number of trees: 100.
- Criterion: Gini.
- Maximum depth: Unlimited.
- Maximum features: Square root.
- Bootstrap: Enabled.
- Minimum samples split: 2.
- Minimum samples leaf: 1.
- Random state: 100.
- One worker.

**3. Grid Search Random Forest (GS-RF)**

Grid Search was used to select a Random Forest configuration.

- Number of trees: 9, 12, 15, 18, 21, 24, 27.
- Maximum depth: 5–15, every integer.
- Minimum samples leaf: 1–4, every integer.
- Cross-validation: Five folds.
- Scoring: Accuracy.
- Search workers: Four.

The search evaluated 308 parameter combinations and completed 1,540 cross-validation fits plus one refit.

**4. Random Search Random Forest (RS-RF)**

Random Search explored the following parameter space:

- Number of trees: 10–1000, every integer.
- Maximum depth: 10–110, every integer.
- Minimum samples split: 2, 5, 10.
- Number of iterations: 50.
- Cross-validation: Five folds.
- Scoring: Accuracy.
- Random state: 100.
- Search workers: Four.

The search sampled 50 distinct combinations without replacement from 300,273 possible combinations and completed 250 cross-validation fits plus one refit.

**5. AdaBoost**

- Base estimator: Default decision stump.
- Number of estimators: 50.
- Learning rate: 1.0.
- Random state: 100.

**6. XGBoost**

- Boosting rounds: 100.
- Objective: Binary logistic.
- Tree method: Histogram.
- Device: CPU.
- Number of workers: 1.
- Random state: 100.

The paper reports a seed value of 25 alongside random state 100. This project uses random state 100 as its single effective seed.

### B. Five Sampling Experiments

The five sampling methods were paired with the same fixed XGBoost configuration.

| Method            | Purpose                                                                       | Main Configuration                                                      |
| ----------------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| ROS               | Duplicates minority-class observations                                        | Random state 0                                                          |
| RUS               | Reduces majority-class observations                                           | Without replacement; random state 0                                     |
| SMOTE             | Generates synthetic minority observations using neighboring examples          | 5 neighbors; random state 0                                             |
| ADASYN            | Generates synthetic samples with more attention to difficult minority regions | 5 neighbors; random state 0                                             |
| Borderline-SMOTE2 | Generates synthetic observations near class boundaries                        | Borderline-2; 5 neighbors; 10 danger-neighbor parameter; random state 0 |

All samplers use the automatic binary sampling strategy.

### Training Counts After Sampling

| Sampling Method   |     No |    Yes |  Total |
| ----------------- | -----: | -----: | -----: |
| ROS               | 27,937 | 27,937 | 55,874 |
| RUS               |  3,710 |  3,710 |  7,420 |
| SMOTE             | 27,937 | 27,937 | 55,874 |
| ADASYN            | 27,937 | 27,984 | 55,921 |
| Borderline-SMOTE2 | 27,937 | 27,937 | 55,874 |

ADASYN produced 47 more minority observations than majority observations because its neighborhood-based allocation can result in a slightly different final count.

### Overall Experimental Budget

The completed experiments included:

- Nine fixed classifier fits.
- 1,540 Grid Search fold fits plus one refit.
- 250 Random Search fold fits plus one refit.

**Total: 1,801 classifier fits**, including the eleven final trained pipelines.

The full experimental budget was completed without reducing the approved search ranges, iterations or folds.

## 11. Evaluation Metrics

All eleven models were evaluated on the same original test observations.

The positive class is:

```text
yes = 1
```

The following metrics were calculated:

| Metric    | Meaning                                                                                        |
| --------- | ---------------------------------------------------------------------------------------------- |
| Accuracy  | Percentage of all predictions that are correct                                                 |
| Precision | Of the customers predicted as subscribers, how many actually subscribed                        |
| Recall    | Of the actual subscribers, how many were correctly identified                                  |
| F1-score  | Harmonic mean of precision and recall                                                          |
| ROC AUC   | Measures how well a model distinguishes the two classes across different prediction thresholds |

Subscriber precision, recall and F1 are calculated for class 1.

Confusion matrices use the following order:

```text
[no, yes]
```

The native classifier prediction threshold was used. No test-set threshold tuning was performed.

## 12. Experimental Results

The following table contains the completed test results.

Precision, recall and F1 refer to the subscriber class (`yes`).

| Model                       | Accuracy | Precision |     Recall |         F1 |    ROC AUC |
| --------------------------- | -------: | --------: | ---------: | ---------: | ---------: |
| Decision Tree               |   0.8913 |    0.5438 |     0.4129 |     0.4694 |     0.7928 |
| Random Forest               |   0.8925 |    0.5521 |     0.4060 |     0.4679 |     0.8899 |
| Grid Search RF              |   0.8981 |    0.6227 |     0.3167 |     0.4198 |     0.9083 |
| Random Search RF            |   0.8986 |    0.6058 |     0.3680 |     0.4578 |     0.9077 |
| AdaBoost                    |   0.8922 |    0.5725 |     0.2926 |     0.3873 |     0.8882 |
| XGBoost                     |   0.8966 |    0.5761 |     0.4243 |     0.4887 |     0.9094 |
| ROS + XGBoost               |   0.8434 |    0.4096 |     0.7815 | **0.5375** |     0.9041 |
| RUS + XGBoost               |   0.8195 |    0.3785 | **0.8569** |     0.5250 |     0.9022 |
| SMOTE + XGBoost             |   0.8940 |    0.5534 |     0.4623 |     0.5038 | **0.9104** |
| ADASYN + XGBoost            |   0.8948 |    0.5578 |     0.4642 |     0.5067 |     0.9102 |
| Borderline-SMOTE2 + XGBoost |   0.8863 |    0.5115 |     0.5199 |     0.5157 |     0.8996 |

### Important Findings

**Highest subscriber F1 — ROS + XGBoost**

Random Over-Sampling achieved an F1-score of 0.5375. It detected 1,234 actual subscribers, compared with 670 detected by unsampled XGBoost.

However, false positives increased from 493 to 1,779.

**Highest recall — RUS + XGBoost**

Random Under-Sampling achieved a recall of 0.8569, identifying the largest proportion of actual subscribers.

Its precision was lower at 0.3785, meaning more customers predicted as subscribers did not actually subscribe.

**Highest ROC AUC — SMOTE + XGBoost**

SMOTE achieved the highest ROC AUC of 0.9104, showing strong overall discrimination between the two classes across prediction thresholds.

These findings show that sampling methods create different trade-offs between finding subscribers and avoiding unnecessary positive predictions.

The most appropriate model depends on the practical cost of missed subscribers and false alarms.

## 13. Comparison with the Original Paper

The results were compared with the published values from Tables 7 and 8.

### Unsampled XGBoost

| Metric    | Published Table 7 | Our Result |
| --------- | ----------------: | ---------: |
| Accuracy  |              0.90 |     0.8966 |
| Precision |              0.59 |     0.5761 |
| Recall    |              0.43 |     0.4243 |
| F1-score  |              0.50 |     0.4887 |
| ROC AUC   |              0.91 |     0.9094 |

Our unsampled XGBoost result is relatively close to the paper's Table 7 values.

The paper's conclusion also mentions an F1-score of 0.51, while its table and Figure 8 show 0.50. The published discrepancy is preserved.

### Borderline-SMOTE2 + XGBoost

| Metric    | Published Table 8 | Our Result |
| --------- | ----------------: | ---------: |
| Accuracy  |              0.87 |     0.8863 |
| Precision |              0.87 |     0.5115 |
| Recall    |              0.87 |     0.5199 |
| F1-score  |              0.87 |     0.5157 |
| ROC AUC   |              0.94 |     0.8996 |

The difference is substantial and must be explained honestly.

### Important Evaluation Difference

The paper's Figure 8 uses:

- 11,985 non-subscribers.
- 1,579 subscribers.
- 13,564 total observations.

The paper's Figure 10 uses:

- 11,985 non-subscribers.
- 11,984 subscribers.
- 23,969 total observations.

Our evaluation uses the original natural-prevalence test set of 13,564 observations for every model.

The nearly balanced evaluation population in Figure 10 is different from our test population. Precision and F1 are affected by class prevalence. Consequently, the difference between our Table 8 comparison and the paper's result cannot be attributed only to the sampling algorithm.

The exact construction of the paper's Figure 10 evaluation population is not established by the published figure.

## 14. Limitations

The project has several limitations:

1. **Incomplete preprocessing details:** The paper does not provide a complete encoding dictionary or transformation code. Some mappings are reconstructed assumptions.
2. **Duration encoding:** The approved chronological duration mapping differs from three of the five examples in Figure 7.
3. **Undocumented model settings:** Some estimator parameters and software defaults are not specified by the authors.
4. **Evaluation population:** The paper's Figure 10 uses a substantially different, almost balanced population.
5. **Synthetic categorical values:** Integer-encoded categories can produce fractional values during SMOTE-style interpolation. These synthetic values do not necessarily represent valid real-world categories.
6. **Retrospective prediction:** Call duration is known only after the telephone call. Therefore, this model is not a genuine pre-call customer targeting system.
7. **Dataset split:** A shuffled holdout does not directly measure performance on future campaigns or unseen time periods.

These limitations should be considered when interpreting the model results.

## 15. Results and Output Files

The completed notebook and experimental outputs are included in the project.

| File                                          | Description                                          |
| --------------------------------------------- | ---------------------------------------------------- |
| `notebooks/bank_marketing_reproduction.ipynb` | Complete executable workflow with saved results      |
| `src/preprocessing.py`                        | Reusable preprocessing transformer                   |
| `results/final_evaluation.csv`                | Final metrics for all eleven models                  |
| `results/paper_comparison.csv`                | Published-versus-reproduced metric comparison        |
| `results/grid_search_cv.csv`                  | Grid Search candidate and cross-validation results   |
| `results/random_search_cv.csv`                | Random Search candidate and cross-validation results |
| `results/confusion_matrices.png`              | Confusion matrices for the eleven models             |
| `results/roc_curves.png`                      | ROC curves for the eleven models                     |

The report and presentation are placed in `submission/` when the final academic documents have been prepared.

## 16. Conclusion

This project implemented and compared eleven machine learning experiments for predicting term-deposit subscriptions using the Bank Marketing dataset.

The experiments demonstrate that handling class imbalance can improve minority-class detection, but the improvement depends on the evaluation metric.

Random Over-Sampling with XGBoost achieved the highest subscriber F1-score in our experiments, while Random Under-Sampling achieved the highest recall. SMOTE achieved the highest ROC AUC.

The results also demonstrate why accuracy alone is not sufficient for evaluating models on imbalanced datasets.

Although some results are close to those published in the original study, other differences remain. These differences are explained by reconstructed preprocessing decisions, unspecified model settings and the different evaluation populations.

Overall, the project provides a reproducible implementation of the described experiments while clearly documenting the assumptions, limitations and differences from the original paper.

## 17. References

1. Nasir, F., Ahmed, A. A., Kiraz, M. S., Yevseyeva, I., & Saif, M. (2024). Data-Driven Decision-Making for Bank Target Marketing Using Supervised Learning Classifiers on Imbalanced Big Data. _Computers, Materials & Continua_, 81(1), 1703–1728. https://doi.org/10.32604/cmc.2024.055192

2. Moro, S., Rita, P., & Cortez, P. (2014). _Bank Marketing_ [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

3. scikit-learn documentation: https://scikit-learn.org/stable/user_guide.html

4. imbalanced-learn documentation: https://imbalanced-learn.org/stable/user_guide.html

5. XGBoost documentation: https://xgboost.readthedocs.io/

6. pandas documentation: https://pandas.pydata.org/docs/

7. NumPy documentation: https://numpy.org/doc/

8. Matplotlib documentation: https://matplotlib.org/stable/

9. Jupyter documentation: https://jupyter.org/

10. uv documentation: https://docs.astral.sh/uv/

## 18. Acknowledgement

OpenAI ChatGPT and Codex assisted with research analysis, implementation, code review, experiment verification and preparation of project documentation.

The implementation, saved notebook outputs and experimental result tables provide the evidence for the reported findings.

This project was completed individually by **Muhammad Saad (FA24-BCS-076)**.

---
## License

The original source code developed for this project, including `src/preprocessing.py` and the project's original notebook code, is licensed under the MIT License. See the `LICENSE` file for details.

### Third-Party Materials

- **Bank Marketing Dataset:** Licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). Original dataset by S. Moro, P. Rita and P. Cortez. https://doi.org/10.24432/C5K306
- **Research Paper:** The original article states a Creative Commons Attribution 4.0 International (CC BY 4.0) licence. Please retain its authorship, citation and attribution.
- **External Libraries:** Python packages and other third-party components retain their respective licences.

The MIT License does not replace or override the licences of third-party materials included in this repository.
