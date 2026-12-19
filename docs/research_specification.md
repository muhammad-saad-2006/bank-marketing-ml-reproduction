# Bank marketing reproduction specification

Phase 1 records the assignment, the published experiment and read-only checks on the supplied data. All classifier scores below are published values. Paper citations use printed journal pages (PDF page 1 is p. 1703).

## 1. Assignment requirements

Source: the supplied one-page COMSATS Lahore brief, *AIC354 – Machine Learning Fundamentals, Lab Assignment 5: Final Project Submission*, p. 1. These are requirements for final submission. The student's current request authorizes only this Phase 1 specification.

| Deliverable | What the professor requires |
|---|---|
| Final report (PDF) | Give the paper title and full citation, problem and objectives, dataset and preprocessing, implemented methodology and model architecture, experimental setup, obtained results with suitable tables, graphs and figures, comparison with the paper, explanation of differences, limitations, conclusion and references. |
| Jupyter notebook (.ipynb) | Submit a complete executable implementation covering dataset processing, training, testing and evaluation, including experimental outputs. |
| Approved original paper | Include the PDF, or an authorised full-text link if redistribution is restricted. This paper states CC BY 4.0 on p. 1703 and requires attribution. |
| Student declaration | Include the supplied declaration in the final report, signed by **each** student. The required wording appears below. |
| Presentation | Submit PowerPoint or PDF, **at most eight slides**. Cover the paper, problem, dataset, methodology, implementation, results, comparison with published results and conclusion. |

> I/We declare that I/we have invested a credible and reasonable amount of time in understanding the research paper, developing, implementing, testing and evaluating the submitted project. I/We have actively contributed to the project and understand its methodology, implementation and experimental results. All external resources, borrowed code and AI-assisted contributions have been appropriately acknowledged.

Work individually or in a group of at most two. Use the paper approved in Assignment 3 unless the instructor authorises a change, and base implementation on the Assignment 4 development plan. Include all members' names and registration numbers. Submit all deliverables in **one ZIP through CUonline** by the announced deadline. Recommended filename: `AIC354_Lab_Assignment_5_GroupXX.zip`. The PDF gives neither the date nor individual lab slots. Prior approval and alignment with the Assignment 4 plan cannot be verified from the supplied materials.

All students must present during their allotted lab slot. Missing the presentation may lead to negative marking and a lower lab-exam grade. Each member must independently explain and demonstrate the project, including how the data were processed, how the models were trained and tested, what the measurements mean and why results differ. Exact numerical agreement is optional. An explanation of differences is required. (Assignment, p. 1.)

## 2. Research paper methodology

**Paper.** Fahim Nasir, Abdulghani Ali Ahmed, Mehmet Sabir Kiraz, Iryna Yevseyeva and Mubarak Saif (2024). “Data-Driven Decision-Making for Bank Target Marketing Using Supervised Learning Classifiers on Imbalanced Big Data.” *Computers, Materials & Continua*, 81(1), 1703–1728. [Original PDF](research_paper.pdf) · [DOI](https://doi.org/10.32604/cmc.2024.055192)

**Question.** Can supervised classifiers identify the relatively few clients who subscribe to a term deposit after a Portuguese bank's telephone campaign? The objectives are to understand patterns in campaign data, compare classifiers on the minority class and see whether resampling improves the strongest baseline. F1 is central because high accuracy alone can conceal missed subscribers. The authors used a Kitchenham–Charters literature review to select methods. Tables 2–3 summarize other studies. Tables 7–8 contain this study's experiments. (Abstract, p. 1703; pp. 1707–1710, Figs. 2–4; pp. 1713–1717; pp. 1723–1724.)

**Workflow.** Explore and visualize raw variables, bin selected features, assign integer codes, compare six unsampled configurations, then pair XGBoost with five samplers. Fig. 6 illustrates age and job by outcome. The paper describes removing outliers and missing values in general but gives no thresholds or removed-row counts. The reported train/test totals account for all input rows. (pp. 1707–1708, Fig. 3; pp. 1718–1722, Fig. 6 and Table 6.)

**Split.** After feature engineering, scikit-learn's `train_test_split`, 70% training and 30% testing, random state 100, gave 31,647 and 13,564 rows respectively, each with 16 predictors. Shuffle and stratification arguments are unreported. A read-only check of the supplied row order using an unstratified seed-100 permutation gives exactly the Fig. 8 test supports, 11,985 no and 1,579 yes. This supports that interpretation without proving the authors' code or row identities. (p. 1718; Fig. 8, p. 1723.)

**Feature specification.** The following reproduces the bins, labels and code ranges in Table 6. A list beside a numeric range establishes the available categories and range, but does not by itself verify each category's integer. Fig. 7 supplies a five-row cross-check. (p. 1719; Fig. 7 and Table 6, p. 1722.)

| Raw → engineered | Published groups or mapping | Evidence and limits |
|---|---|---|
| y, default, housing, loan | no → 0, yes → 1 | Binary mapping in Table 6. Separate y from predictors. |
| age → agecat | Young, middle-aged, aged-adults, old-age, senior citizen; 0–4 | No numeric age cutoffs. |
| job → jobcat | Unknown, dependent, blue-collar, white-collar, business-owner, retired; 0–5 | No complete grouping of the 12 original occupations or code dictionary. |
| marital | Prose lists married → 0, single → 1, divorced → 2. Table lists married/unmarried and 0/1. | Fig. 7 includes code 2. The three descriptions do not give one consistent mapping. |
| education | Unknown, secondary, tertiary, primary; stated range 0–4 | Four labels, five possible integers. |
| contact | Cellular, telephone, unknown; 0–2 | Fig. 7 supports unknown → 2 if row order is preserved. |
| poutcome | Unknown, failure, other, success; 0–3 | Same row check supports unknown → 3, despite its first position in Table 6. |
| balance → balcat | −8019–0, 1–1000, 1001–10000, 10001–25000, 25000+ euros; 0–4 | Meaning of 25000+ at the shared endpoint is unstated. |
| day → daycat | 1–7, 8–14, 15–21, 22–28, 29–31; 0–4 | Day of month. |
| month → monthcat | Aug–Oct, Nov–Jan, Feb–Apr, May–Jul; 0–3 | Nov–Jan crosses the year boundary. |
| duration → durationcat | 1–2, 3–4, 5–6, 7–8, 9–10, 10+ minutes; 0–5 | Raw seconds include 0. Rounding, partial minutes and boundary rules are unspecified. |
| campaign → campaigncat | 1–5, 6–10, 11–15, 16–20, 21–25, 25+; 0–5 | Table spells this “Compaigncat”. The treatment of exactly 25 needs a rule. |
| pdays → pdayscat | 1–100, 101–200, 201–300, 301+, no contact; 0–4 | Raw −1 means no prior contact. First five rows support −1 → 4. |
| previous → previouscat | 0, 1–50, 51–100, 101–150, 151–200, 200–275; 0–5 | Exactly 200 appears in both printed intervals. |

**What the screenshot adds.** If Fig. 7 retains the CSV's first five rows in order, ages 58, 44 and 33 map to 3, 2 and 1. Married and single map to 1 and 2. Tertiary, secondary and unknown education map to 2, 1 and 3. Management, technician, entrepreneur and unknown job map to 5, 0, 1 and 4. Balances 2143, 29 and 2 map to 3, 1 and 1. Durations 261, 151, 76, 92 and 198 seconds map to 3, 2, 0, 0 and 2. These are row-level inferences, not full dictionaries. In particular, assigning 0 upward in printed bin order would encode 2143 as 2, unlike the screenshot. (Local CSV, first five data rows; Fig. 7, p. 1722.)

## 3. Dataset details

The supplied [bank-full.csv](../data/raw/bank-full.csv) exists. It is 4,610,348 bytes, uses a semicolon delimiter and double-quoted text, and has 45,211 data rows plus a header. Every data row has 17 fields. SHA-256: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`. The table follows actual column order. Types are from reading the whole file with pandas and `sep=";"`. Field meanings follow the older bank-full variant. [UCI Bank Marketing data dictionary](https://archive.ics.uci.edu/dataset/222/bank)

| Column | Inferred type | Meaning and observed values |
|---|---|---|
| age | int64 | Years, 18–95 |
| job | str | Occupation, 12 labels including unknown |
| marital | str | Married, single or divorced |
| education | str | Primary, secondary, tertiary or unknown |
| default | str | Credit in default, yes/no |
| balance | int64 | Average annual balance in euros, −8,019 to 102,127 |
| housing | str | Housing loan, yes/no |
| loan | str | Personal loan, yes/no |
| contact | str | Cellular, telephone or unknown |
| day | int64 | Day of last contact, 1–31 |
| month | str | Month of last contact, 12 labels |
| duration | int64 | Last contact length, 0–4,918 seconds |
| campaign | int64 | Contacts this campaign including last contact, 1–63 |
| pdays | int64 | Days since previous campaign contact, −1 to 871 |
| previous | int64 | Number of prior campaign contacts, 0–275 |
| poutcome | str | Previous campaign outcome, unknown/failure/other/success |
| y | str | Term-deposit subscription, yes/no |

**Completeness.** Zero empty fields, zero pandas missing values and zero duplicate **whole rows**. Literal `unknown` occurs in job (288), education (1,857), contact (13,020) and poutcome (36,959). These labels carry information about unavailable attributes. Row uniqueness does not establish unique clients. There are three zero-duration calls and 22 records with campaign = 25. No record has balance = 25,000, previous = 200 or pdays = 0.

**Paper comparison.** The file contains 39,922 no (88.3015%) and 5,289 yes (11.6985%). Shape, class counts, no nulls, age range, modal age of 32 (2,085 rows) and most frequent job of blue-collar (9,732 rows) agree with pp. 1718 and 1720–1721, Fig. 6. The paper gives both 11.69% (p. 1718) and 11.70% (p. 1725). The counts round to 11.70%. The paper gives no duplicate count.

## 4. Model configurations

Published settings from Table 4, pp. 1718–1719. The authors used Python/Jupyter, scikit-learn and imbalanced-learn. Estimator settings omitted below were not specified. Library versions are missing.

| Unsampled classifier | Configuration and tuning |
|---|---|
| Decision tree | Gini criterion, maximum depth 3, random state 25. |
| Random forest (RF) | Random state 100. Number of trees and remaining parameters not reported for this baseline. |
| Grid-search RF (GS-RF) | GridSearchCV, 5-fold CV, accuracy scoring, 4 jobs. Trees {9, 12, 15, 18, 21, 24, 27}, maximum depth 5 to 15, minimum samples per leaf 1 to 4. Depth/leaf steps not printed. Reported winner: depth 14, minimum leaf size 4, 24 trees, random state 1, minimum split size 2, max features “auto”, Gini. Best estimator then applied to train/test data. |
| Random-search RF (RS-RF) | RandomizedSearchCV, 50 draws, 5-fold CV, verbosity 2. Trees 10 to 1000, depth 10 to 110, minimum split sizes {2, 5, 10}, random state 100. Exact candidate sequences/distributions, score, winning settings and whether the seed also reached the underlying forest are unreported. |
| AdaBoost | scikit-learn ensemble classifier, random state 100. Base estimator, number of estimators, learning rate and algorithm unspecified. |
| XGBoost | Paper gives “seed size” 25, “n-thread” 1 and random state 100. No full constructor or effective seed/alias precedence. Remaining boosting settings and defaults unreported. |

## 5. Sampling experiments

Each experiment pairs **one** sampler with the same XGBoost configuration. All five samplers use random state 0. Table 4, p. 1719 and §4.3/Table 8, p. 1724 establish these pairings. The selection rationale is on p. 1717.

| Sampler | Operation |
|---|---|
| Random oversampling (ROS) | Repeat minority observations. |
| Random undersampling (RUS) | Select a smaller majority sample. |
| SMOTE | Synthesize minority examples between neighbors. |
| ADASYN (paper: AdaSyn) | Generate more examples in minority neighborhoods that are harder to classify. |
| Borderline SMOTE2 | Use the borderline-2 variant to generate examples near the class boundary. |

The paper omits per-method sampling ratios, neighbor settings, replacement settings, resampled training counts and the precise order of sampling and splitting. Fig. 3 (p. 1708) groups sampling with preprocessing. Figs. 8 and 10 show materially different evaluation populations (section 7).

## 6. Evaluation metrics

Treat subscribed/yes = 1 as positive. TP and TN are correct positive and negative predictions. FP is a false alarm, FN a missed subscriber. Fig. 5 and Table 5 (p. 1720) give the confusion matrix and first four formulas. Figs. 8 and 10 (pp. 1723–1724) identify the AUC as ROC AUC.

| Metric | Meaning |
|---|---|
| Accuracy | (TP + TN) / all cases. Predicting no for everyone would yield 88.30% on the full raw dataset. |
| Precision | TP / (TP + FP). Of predicted subscribers, how many subscribed? |
| Recall | TP / (TP + FN). Of actual subscribers, how many were found? |
| F1 | 2TP / (2TP + FP + FN). Primary comparison for yes. It balances precision and recall. |
| ROC AUC | Area under the curve of true positive rate against false positive rate as the score threshold varies. The probability/score extraction code and classification threshold are unreported. |

Fig. 8 identifies the class-1 row used for XGBoost's precision, recall and F1 in Table 7. The figures also show class support (how many actual examples were evaluated). Reporting support matters when comparing precision and F1 across experiments.

## 7. Published results

Unsampled data, Table 7, p. 1723. Values are transcribed as printed, including inconsistencies.

| Classifier | Accuracy | Precision | Recall | ROC AUC | F1 |
|---|---:|---:|---:|---:|---:|
| Decision tree | 0.88 | 0.51 | 0.26 | 0.79 | 0.35 |
| Random forest | 0.89 | 0.54 | 0.37 | 0.85 | 0.44 |
| RS-RF | 0.90 | 0.61 | 0.36 | 0.91 | 0.46 |
| GS-RF | 0.90 | 0.65 | 0.30 | 0.91 | 0.41 |
| AdaBoost | 0.89 | 0.59 | 0.59 | 0.89 | 0.41 |
| XGBoost | 0.90 | 0.59 | 0.43 | 0.91 | 0.50 |

Sampled XGBoost experiments, Table 8, p. 1724.

| Sampler | Accuracy | Precision | Recall | ROC AUC | F1 |
|---|---:|---:|---:|---:|---:|
| ROS | 0.83 | 0.84 | 0.79 | 0.90 | 0.82 |
| RUS | 0.84 | 0.83 | 0.85 | 0.90 | 0.84 |
| SMOTE | 0.85 | 0.86 | 0.84 | 0.92 | 0.85 |
| ADASYN | 0.84 | 0.85 | 0.83 | 0.92 | 0.84 |
| Borderline SMOTE2 | 0.87 | 0.87 | 0.87 | 0.94 | 0.87 |

**What changed between the figures.** Fig. 8 (p. 1723) shows 11,985 no and 1,579 yes on the baseline test set (13,564 total), ROC AUC 0.909 and yes-class F1 0.50. Fig. 10 (p. 1724) shows 11,985 no and 11,984 yes (23,969 total), ROC AUC 0.938 and yes-class F1 0.87. Its positive support alone exceeds all 5,289 original positives. The reported improvement therefore compares two different test populations. The figures establish that fact, but do not identify how the second population was constructed or establish train/test overlap. The other four sampler rows have no published test supports.

**Interpretation.** GS-RF has the highest baseline precision. GS-RF, RS-RF and XGBoost tie on rounded baseline AUC. XGBoost has the highest tabulated baseline F1 and Borderline SMOTE2 the highest sampled F1. The feature importance charts emphasize call duration (Figs. 9 and 11, pp. 1723 and 1725). Fig. 9 ranks pdayscat second and contact third, while the narrative singles out duration and contact (p. 1722).

## 8. Missing or ambiguous information

| Issue | Consequence for reproduction |
|---|---|
| Incomplete bins and encoding (Table 6/Fig. 7, p. 1722; marital prose, p. 1719) | Age boundaries, job groups, category codes, duration conversion and some endpoints cannot be uniquely reconstructed. Fig. 7 shows a processed file named wrangledbank.csv. The supplied raw CSV and five illustrated rows do not recover it. |
| Cleaning and column order (pp. 1707–1708, 1718, 1722) | No outlier rule or executable pipeline. Fig. 7 shows an engineered column order, but the actual estimator input code is absent. |
| Search and software (Table 4, pp. 1718–1719) | CV fold construction, all search values, package versions, effective defaults and full seeds are missing. The text says several parameter/seed trials were run but does not identify which evaluation data drove all choices. |
| Conflicting metrics (Table 7/Fig. 8, p. 1723; pp. 1724–1726) | AdaBoost precision = recall = 0.59 implies F1 about 0.59 for the same class, inconsistent with 0.41. XGBoost F1 is 0.50 in the table and figure, 0.51 in prose. Preserve both readings. The p. 1724 claim of improvement across all metrics also conflicts with accuracy falling from 0.90 to 0.87 for Borderline SMOTE2. |
| Sampled evaluation (Fig. 10/Table 8, p. 1724) | Almost balanced evaluation changes the meaning of precision, accuracy and F1 for marketing at natural prevalence. Sampler order, test provenance and per-sampler supports remain unresolved. |
| Scope of evidence (pp. 1725–1726) | The authors describe minimal overfitting. There is no independent external validation, uncertainty interval or published train/test gap establishing that conclusion. |

## 9. Reproduction risks and hardware feasibility

**Feasible on CPU.** The specified Windows laptop (Core i5-8365U, 16 GB RAM, integrated graphics) should handle the data, the six classifiers and the five sampling experiments. The raw file is about 4.6 MB. Even a dense 45,211 × 16 array of 64-bit numbers is about 5.8 MB before overhead. This is a capacity estimate. Runtime and peak memory have not been benchmarked. A dedicated GPU is unnecessary for the published single-thread XGBoost configuration. (Dataset audit above; Table 4, pp. 1718–1719.)

**The search budget is the main cost.** If every integer in the published depth and leaf ranges is included, GS-RF requires 7 × 11 × 4 = 308 combinations and 1,540 fold fits, plus refit. RS-RF requires 50 × 5 = 250 fold fits, plus refit, potentially with up to 1,000 trees per fit. It can cost more despite fewer fits. Run searches sequentially and avoid nesting parallelism. Keep the published grid's four jobs if resources permit. If Windows workers exhaust RAM, fewer concurrent workers change execution settings only. Using the reported grid winner directly skips tuning and must be labelled a reduced reproduction. Reducing randomized draws changes the experiment and needs approval. No reduction is assumed. (Table 4, pp. 1718–1719.)

**Threats to interpretation.**

- Sampling before a split could place copies or related synthetic examples on opposite sides. The changed supports are confirmed. The exact sequence and any overlap are unverified. A fixed raw holdout and training-only resampling would give a fair comparison at the natural prevalence, with a documented difference from Fig. 10. (Fig. 3, p. 1708; Figs. 8 and 10, pp. 1723–1724.)
- Last-call duration is known only after the call. It is legitimate for retrospective classification, but unavailable when selecting whom to call. Keep it when reproducing the paper and qualify any pre-call targeting claim. (Figs. 9 and 11, pp. 1723 and 1725; [UCI field definitions](https://archive.ics.uci.edu/dataset/222/bank).)
- Integer codes impose distances between categories such as occupations. SMOTE-style interpolation can create fractional codes with no valid category meaning. A categorical sampler would be a different method. (Table 4, p. 1719; Table 6, p. 1722.)
- Choosing seeds or models by repeated inspection of test scores could inflate results. The paper reports repeated trials but does not specify that it used the test set this way. Grid search optimizes accuracy although the study selects its baseline by F1. The source file is date-ordered, so a shuffled holdout also answers a different question from forecasting future campaigns. (pp. 1718–1719, Table 4; p. 1723, Table 7; [UCI dataset description](https://archive.ics.uci.edu/dataset/222/bank).)

## 10. Decisions that require my approval

| Decision for the project owner | Proposed handling for Phase 2 |
|---|---|
| Missing preprocessing details | Approve obtaining the authors' transformation code if available, or approve an explicit mapping sheet before fitting anything. Mark every inferred bin, job grouping, marital/education choice and boundary. Check the five illustrated rows and record discrepancies. Retain all rows unless a documented rule justifies exclusions. |
| Split and sampled evaluation | Use the unstratified, shuffled seed-100 split consistent with Fig. 8. Keep its 13,564 original test rows fixed. Apply samplers only to training data and inside training folds if used in CV. Label comparison with Table 8 as a different evaluation protocol. |
| Software and tuning assumptions | Record actual versions, defaults, grid steps, random-search candidates, CV rules, effective XGBoost seed and sampler settings. If the installed forest rejects historical “auto”, document and approve its classifier equivalent “sqrt”. Retain all reported search trials unless a measured hardware limit warrants a separately approved reduction. |
| Published comparison targets | Use the tables as printed, flag the AdaBoost contradiction and compare unsampled XGBoost against 0.50 with the prose value 0.51 alongside it. Interpret sampled differences together with support and prevalence. |

**Phase 2 after review.** Build the executable notebook around a read-only CSV audit, age and job/outcome EDA, the approved transformation dictionary and split checks. Implement the six unsampled configurations and five XGBoost/sampler pairings. Capture settings, class supports, confusion matrices, five metrics, ROC curves and importance plots. Place obtained and published scores side by side and explain discrepancies for the report and presentation. Phase 1 ends at this specification.
