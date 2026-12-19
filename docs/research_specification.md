# Bank marketing reproduction specification

Phase 1 records the assignment, the published experiment and read-only checks on the supplied data. All classifier scores below are published values. Paper citations use printed journal pages (PDF page 1 is p. 1703).

## 1. Assignment requirements

Source: the supplied one-page COMSATS Lahore brief, *AIC354 – Machine Learning Fundamentals, Lab Assignment 5: Final Project Submission*, p. 1. These are requirements for final submission. Phase 2 designs the implementation. Student review precedes any model fitting.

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

## 10. Phase 2 reproduction protocol for approval

This design uses the Phase 1 evidence above. Values marked **proposed** are choices for our implementation. They must not be attributed to the authors. Assignment 5 p. 1 was reviewed directly. The individual project will need a runnable notebook, actual outputs and an explanation of differences. The Assignment 4 plan is unavailable in this conversation, so alignment with it remains unverified.

### Sources for preprocessing

Table 6 and Fig. 7 on p. 1722 are the primary evidence, together with the conflicting marital example on p. 1719. Fig. 7 displays five output rows read from a processed file. It supplies neither the file nor its transformation code. The paper's availability statement points to the raw UCI data (p. 1726). Searches by title, DOI, author and processed filename did not locate a verifiable public author implementation or supplement for the 2024 experiment. That finding applies to all features below. The later study by Nasir and colleagues repeats many group labels but uses one-hot encoding for several variables. Its Table 7 and discussion do not establish the 2024 dictionary. [2024 published paper](https://doi.org/10.32604/cmc.2024.055192) · [Later study, Table 7](https://doi.org/10.1371/journal.pone.0348767.t007)

### Proposed feature dictionary

Use integer-valued bins with inclusive endpoints in the table below. “Figure” evidence assumes the screenshot preserves the first five raw records. Compare those records as a transcription check, including y separately. Agreement on five examples cannot validate unpictured bins. Inputs are validated against the raw schema in section 3. Preserve unknown labels, all rows and raw row order. An unexpected token, missing field or uncovered value raises a descriptive validation error. Do not infer a new category or cut point from the test set.

| Feature | Published evidence and open question | Proposed mapping |
|---|---|---|
| age | Five named groups, no age limits. Figure gives 33→1, 44→2, 58→3. | For the observed adult ages use 18–29→0, 30–39→1, 40–49→2, 50–59→3, 60+→4. Decade breaks are a simple reconstruction. |
| job | Six named groups. Figure supports codes for technician, blue-collar, entrepreneur, unknown and management. Membership of the other seven raw occupations is unresolved. | 0 blue-collar group = blue-collar, technician, housemaid, services. 1 business-owner = entrepreneur, self-employed. 2 dependent = student, unemployed. 3 retired = retired. 4 unknown = unknown. 5 white-collar = management, admin. (the raw token includes the period). These occupational groupings are project conventions. |
| marital | Three codes in the narrative, two in Table 6, codes 1 and 2 visible in the figure. | divorced→0, married→1, single→2. Retains all three raw values and matches the pictured married and single cases. |
| education | Four labels and printed range 0–4. Only three labels anchored by the figure. | primary→0, secondary→1, tertiary→2, unknown→3. No fifth label observed. |
| default, housing, loan, y | No/yes and 0/1 stated individually for each. | no→0, yes→1 for each. Keep y out of X at every step. |
| contact | Three labels and codes 0–2, figure anchors unknown. | cellular→0, telephone→1, unknown→2. |
| poutcome | Four labels and codes 0–3, figure anchors unknown. | failure→0, other→1, success→2, unknown→3. |
| balance | Table gives five euro intervals. Figure supports 1–1000→1 and 1001–10000→3. Other codes and ownership of 25000 are unresolved. | ≤0→0, 1–1000→1, 1001–10000→3, 10001–25000→2, ≥25001→4. |
| day | Five intervals, figure supports day 5→0. | 1–7→0, 8–14→1, 15–21→2, 22–28→3, 29–31→4. |
| month | Four three-month groups, figure supports May→3. | Aug/Sep/Oct→0, Nov/Dec/Jan→1, Feb/Mar/Apr→2, May/Jun/Jul→3. Match lowercase raw abbreviations. |
| duration | Six minute bands, no conversion or zero rule. Figure supports 76/92 s→0, 151/198 s→2, 261 s→3. | Treat positive seconds as minutes rounded up, put 0 in the first band, assign exactly 10 minutes to the 9–10 band. Equivalent second intervals: 0–120→0, 121–240→1, 241–360→2, 361–480→3, 481–600→4, ≥601→5. This ordered reconstruction differs from three Figure 7 codes. See the final decision below. |
| campaign | Six intervals, ambiguous “25+”. Figure supports one contact→0. | 1–5→0, 6–10→1, 11–15→2, 16–20→3, 21–25→4, ≥26→5. |
| pdays | Table gives four day ranges and “no contact”; raw sentinel −1 and figure support code 4. No rule for zero, which is absent. | 1–100→0, 101–200→1, 201–300→2, ≥301→3, −1→4. Reject 0 or any other negative. |
| previous | Six intervals, 200 printed twice. Figure supports 0→0. | 0→0, 1–50→1, 51–100→2, 101–150→3, 151–200→4, 201–275→5. Values outside the published range require review. |

Use Fig. 7's predictor order: marital, education, default, housing, loan, contact, poutcome, agecat, balcat, daycat, monthcat, durationcat, campaigncat, pdayscat, previouscat, jobcat. Apply the same dictionary to all models. Validate both sides of every cut, the three zero-duration records, the sentinel and the year-crossing month group. Retain duration to reproduce the retrospective study. A pre-call model would need a different feature definition. Integer code assignments matter even for trees because splits order the codes. They also change nearest-neighbor distances.

### Split, fitting and evaluation

1. Check file identity, schema and row IDs first. Reserve the raw holdout with `train_test_split(test_size=0.30, shuffle=True, stratify=None, random_state=100)`. Expected training counts are 27,937 no and 3,710 yes. Expected test counts are 11,985 no and 1,579 yes. Assert disjoint indices and complete coverage. The split is based on section 2 and Fig. 8, p. 1723.
2. Use training rows for outcome-based EDA and all model choices. Fixed mappings need no learned cutoffs. Package their validation and transformation as a cloneable pipeline step that receives training rows on fit. Use an imbalanced-learn pipeline in this order: preprocessing, optional sampler, classifier. Keep raw feature codes as float64 values entering samplers so fractional synthetic coordinates survive. No standardization, rounding synthetic values, class weighting or alternative categorical sampler is proposed. Synthetic categories can be meaningless as customer attributes; interpret them only as model inputs.
3. Give each search the **entire pipeline and raw training set**. Use the same deterministic `StratifiedKFold(n_splits=5, shuffle=False)` folds for both searches. Every fit starts from a fresh pipeline. Only the fitting partition may determine transformations or supply sampler neighbors. Validation and test rows receive transform and predict only. The two searches have no sampler. The five fixed sampler runs have no CV or tuning. If CV is later approved for sampled variants, the sampler stays inside each training fold.
4. Refit each winning pipeline on the full training partition. Fix all eleven configurations before inspecting holdout scores. Use XGBoost for sampling regardless of our baseline ranking, as specified in §4.3. Evaluate every final pipeline once on the same original test rows. Record class supports, ordered confusion matrix [no, yes], accuracy, binary precision/recall/F1 for label 1 (zero_division=0), and ROC AUC from the probability column for class 1. Use the estimator's native predict rule for labels, with no threshold search. Store full precision for calculations and round to two decimals for the published comparison.
5. The paper describes preprocessing before splitting (p. 1718). Our fixed dictionary is applied after splitting. Fig. 10 evaluated 23,969 almost balanced cases. Our sampled runs evaluate the original 13,564 cases, as in Fig. 8. Report Tables 7 and 8 separately, with local-minus-published differences and both populations clearly identified. For Table 8, these differences combine protocol and model effects. The figures alone cannot establish leakage. Preserve the AdaBoost and XGBoost reporting conflicts in sections 7–8.

### Model and search settings

Table 4 (pp. 1718–1719) supplies the published settings in section 4. The following resolves implementation choices. All rows use the five holdout metrics above. Apart from the two named searches, fit once on training data with no cross-validation. For unspecified options, use defaults of the exact installed versions below. Record resolved estimator parameters, package versions and XGBoost booster configuration in the executed notebook.

| Model | Reported settings to use | Proposed completion |
|---|---|---|
| Decision tree | DecisionTreeClassifier, Gini, depth 3, seed 25 | Best splitter, minimum split 2, leaf 1, no class weights. |
| Random forest | RandomForestClassifier, seed 100 | 100 trees, unlimited depth, Gini, bootstrap on, sqrt features per split, minimum split 2, leaf 1, one worker. |
| Grid-search RF | GridSearchCV, 5 folds, accuracy, four jobs, seven published tree counts, depth 5–15, leaf 1–4 | Trees [9,12,15,18,21,24,27]; every integer depth 5 through 15 and leaf 1 through 4. Forest seed 1 from reported winner, Gini, sqrt features (historical classifier auto), split 2, bootstrap on, one inner worker. Search and log the actual winner, then compare it to the printed winner. |
| Random-search RF | RandomizedSearchCV, tree range 10–1000, depth 10–110, minimum split [2,5,10], 50 draws, five folds, verbosity 2, seed 100 | Uniform draws without replacement from the Cartesian product of **every integer** in both inclusive ranges and the three split sizes. Score accuracy, four outer workers, seed 100 for both search and forest. Other RF options as above, leaf 1. The candidate spacing and probability law are assumptions. |
| AdaBoost | AdaBoostClassifier, seed 100 | Use estimator=None (default depth-one tree), 50 estimators, learning rate 1.0 and the installed implementation. The historical boosting algorithm is unknown. |
| XGBoost | Paper lists seed 25, random state 100, one thread | Use XGBClassifier with random_state=100 as the single seed. Omit the conflicting seed alias 25. Use n_jobs=1, device=cpu, tree_method=hist, objective=binary:logistic and 100 boosting rounds. Use locked defaults elsewhere, with no early stopping or validation-driven tuning. All sampled variants share this constructor. |

Both searches use refit=True, error_score="raise", pre_dispatch=4 and the same fixed feature order. Use the first highest-ranked candidate under the installed search ordering if tied. Record the candidate lists/draws, best parameters, mean and per-fold accuracy, elapsed time and final refit. Accuracy preserves the published grid objective. Positive-class F1 remains the principal reporting metric.

### Five sampling configurations

Table 4, p. 1719 confirms the sampler names, sampler seed 0 and shared XGBoost settings. Table 8, p. 1724 supplies comparison values. For each row below use the XGBoost constructor above, fit once, use the common holdout and report all five metrics. **Proposed** sampling_strategy="auto" targets class parity in binary data. Log actual counts because synthetic algorithms, especially ADASYN, may generate a different total.

| Method | Installed class and proposed options in addition to random_state=0 |
|---|---|
| ROS | RandomOverSampler(shrinkage=None), duplicate minority cases. |
| RUS | RandomUnderSampler(replacement=False), draw majority cases without replacement. |
| SMOTE | SMOTE(k_neighbors=5). |
| ADASYN | ADASYN(n_neighbors=5). |
| Borderline-SMOTE2 | BorderlineSMOTE(kind="borderline-2", k_neighbors=5, m_neighbors=10). Set kind explicitly because the default selects variant 1. |

### Environment and feasibility

The existing uv project environment was inspected with `uv run --no-sync python -B`. The installed interpreter is 64-bit **Python 3.13.1**. Package metadata returned **NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, imbalanced-learn 0.14.2 and XGBoost 3.4.1**. Read-only constructor, clone and parameter checks covered both search APIs, the baseline classes and the five sampler APIs. The forest compatibility exception is described below. XGBClassifier imported and its proposed options were visible through the wrapper. These checks establish configuration availability only. End-to-end fits, runtime and reproduction scores remain untested.

Forest validation rejects max_features="auto" and accepts "sqrt". AdaBoost exposes estimator, n_estimators, learning_rate and random_state, with no algorithm selector in this environment. The proposed search grid expands to 308 candidates. Both searches accept a pipeline with nested model parameters. BorderlineSMOTE accepts the exact variant string and both neighbor counts. No package change is required for this design.

On the i5-8365U with 16 GB and no dedicated GPU, keep the complete budget: 1,540 grid fold fits plus one refit, then 250 randomized fold fits plus one refit. Execute the searches sequentially with four outer workers and single-worker forests. The 1,000-tree candidates can dominate time and memory. Use bounded dispatch to limit Windows worker overhead. If a resource failure occurs, report the failing configuration and request approval before lowering published concurrency, folds, ranges or draws. Skipping the searches would forfeit the tuning comparison. No reduced search is planned.

### Notebook architecture for implementation after approval

Target: `notebooks/bank_marketing_reproduction.ipynb`. The notebook is the submission entry point. Reusable functions belong in `src/`. Bundle imported source alongside the notebook and use project-relative paths so a clean kernel can run all cells from the extracted ZIP. Keep explanatory text, experiment calls and outputs visible in the notebook. No notebook or modules are created in Phase 2.

| Notebook section | Visible evidence or output | Reusable responsibility in src/ |
|---|---|---|
| 1. Research overview and environment | Paper citation, problem, objectives, retrospective prediction time, declared assumptions, dependencies and versions | Environment and path checks as needed |
| 2. Load and validate | CSV identity and schema, types, nulls, duplicates, target counts | Read-only loader and validation |
| 3. Reserve the holdout | Seed, row counts, class supports and disjointness checks | Deterministic split and index checks |
| 4. Explore training data | Age distribution, job counts by outcome, class imbalance, observed unknowns. Label the training population on plots. | Plot functions shared with evaluation where useful |
| 5. Preprocess | Mapping table, endpoint checks, Figure 7 row comparison using fixed rules, predictor order, retained columns | Cloneable fixed transformer and schema checks |
| 6. Fit unsampled baselines | Six configurations, search settings, CV summaries, winners and timing | Estimator factories and full-pipeline searches |
| 7. Fit sampled XGBoost | Five distinct pipelines, sampler settings, before/after training counts | Sampler construction and training-count recording |
| 8. Evaluate frozen models | One metrics row per model, confusion matrices, ROC curves, support and XGBoost importance plots before/after Borderline-SMOTE2 | Shared evaluator, positive-score extraction and plotting |
| 9. Compare with the paper | Tables 7–8 beside measured scores and differences, supports beside both sets of numbers, qualifications for Fig. 10 | Published-value joins and comparison tables |
| 10. Discuss and conclude | Explain differences, missing author settings, sampling limitations, retrospective use, conclusions and references. Acknowledge sources, borrowed code and AI contributions. | No additional implementation needed |

### Student approval checklist

1. **Feature reconstruction:** Approve the complete dictionary above, including age breaks, all occupation groups, three-category marital status, education codes, balance/duration code order, minute conversion, endpoint ownership, raw unknowns, feature order and retention of duration and all rows. Accept that matching Fig. 7 cannot recover the complete original transformation.
2. **Evaluation population:** Approve the unstratified shuffled seed-100 holdout, training-only preprocessing and sampling, fold-local fitting and a common natural-prevalence test for all runs. Scores against Table 8 will describe a different evaluation protocol.
3. **Models and searches:** Approve installed-version defaults, forest sqrt, forest seeds, all integer candidates, random uniform draws, shared unshuffled stratified CV, accuracy selection, refit and the full CPU budget. Approve XGBoost seed 100 alone, CPU histogram trees and 100 rounds. A future reduction of any published setting requires separate approval.
4. **Sampling and measurement:** Approve the five sampler settings, parity target, float-valued synthetic coordinates without scaling or rounding, no extra CV for fixed models, native label prediction and probability-based ROC AUC. Keep published discrepancies visible and compare class-1 F1 using the table values.
5. **Notebook and packaging:** Approve the single-notebook design, shared src/ functions and inclusion of those functions in the executable submission. Assignment 4 alignment can be reviewed when the plan is supplied.

## Phase 2 — Final Decisions for Student Approval

### 1. Duration: evidence and decision

Table 6 (p. 1722) prints **“1–2, 3–4, 5–6, 7–8, 9–10, 10+ (in minutes)”** and the single code range **“0–5”**. It does not pair individual bands with codes. Figure 7 shows encoded rows without raw seconds or persistent identifiers. The comparison below aligns its displayed indices with the first five data rows of the supplied CSV, excluding the header. Age, occupation and binary fields provide additional row checks. This is evidence for the alignment, not proof of row identity.

| Fig. 7 index | Raw age / occupation | Raw duration (seconds) | Fig. 7 durationcat | Recommended code |
|---:|---|---:|---:|---:|
| 0 | 58 / management | 261 | 3 | 2 |
| 1 | 44 / technician | 151 | 2 | 1 |
| 2 | 33 / entrepreneur | 76 | 0 | 0 |
| 3 | 47 / blue-collar | 92 | 0 | 0 |
| 4 | 33 / unknown | 198 | 2 | 1 |

**Reconstructed assumption.** Encode elapsed time in ascending two-minute bands. For integer seconds use **0–120→0, 121–240→1, 241–360→2, 361–480→3, 481–600→4, 601+→5**. Positive seconds are equivalent to rounding up to a whole minute before applying the printed bands. Include zero in the first band and exactly ten minutes in the fifth. This covers 0–4,918 seconds, including the three zero-length calls.

**Supported by Figure 7 examples only:** the five pictured codes above. **Unresolved:** the authors' rounding, treatment of zero, endpoint ownership and full code permutation. None of the examples lands on a proposed cut point or exceeds six minutes. The proposed codes agree on two rows and differ on three. This deliberate deviation keeps duration ordered for tree splits and neighbor distances without guessing the placement of unseen codes. Do not claim an exact encoding or tune the permutation to match test scores.

### 2. Confidence in the remaining feature mappings

Read this table with the **Proposed feature dictionary** in section 10, which specifies every category, integer endpoint and code. Each classification below applies to the **whole** proposed mapping. Partial evidence does not establish an entire dictionary. The coverage check compared observed raw labels and numeric ranges against those rules across all 45,211 records.

| Feature | Classification | Evidence and implementation decision | Uncovered raw values |
|---|---|---|---|
| age | Reconstructed assumption | Five groups in Table 6. Figure rows support 33→1, 44/47→2, 58→3. Adopt decade cuts at 30, 40, 50, 60. | None |
| job | Reconstructed assumption | Five raw occupations are anchored: technician/blue-collar→0, entrepreneur→1, unknown→4, management→5. Adopt the remaining seven assignments in the dictionary. Group names are published, their complete membership is unresolved. | None |
| marital | Reconstructed assumption | Prefer the figure's married→1 and single→2, assign divorced→0. Table 6 lists two categories and p. 1719 describes a conflicting three-code order. | None |
| education | Reconstructed assumption | Figure supports secondary→1, tertiary→2, unknown→3. Assign primary→0. Four raw categories despite Table 6's 0–4 range. | None |
| default, housing, loan | Confirmed by paper | Table 6 gives no→0 and yes→1 separately for each predictor. Apply as printed. The same confirmed rule encodes the separate target y. | None in any field |
| contact | Reconstructed assumption | Use the listed order cellular→0, telephone→1, unknown→2. Only unknown is pictured. | None |
| balance | Reconstructed assumption | Figure shows 1/2/29 euros→1 and 1506/2143→3. Keep those codes for their respective Table 6 intervals. Adopt the dictionary's remaining codes and assign 25,000 to the lower interval. | None |
| day | Reconstructed assumption | Published intervals, only day 5→0 pictured. Assign successive codes 0–4 in calendar order. | None |
| month | Reconstructed assumption | Published month groups, only May→3 pictured. Assign 0–3 in printed group order, including Nov–Jan. | None |
| campaign | Reconstructed assumption | Published groups, one contact→0 pictured. Adopt increasing codes 0–5. Assign all 22 cases at exactly 25 to code 4. | None |
| pdays | Reconstructed assumption | Figure supports −1→4. Use the four published positive-day groups with ascending codes 0–3. Zero falls outside these rules and is absent in the CSV. | None |
| previous | Reconstructed assumption | Figure supports zero→0. Use printed bin order and give 200 to the 151–200 bin. The printed intervals overlap at 200. | None |
| poutcome | Reconstructed assumption | Figure anchors unknown→3. Assign failure→0, other→1, success→2. | None |

All feature evidence above refers to Table 6/Fig. 7, p. 1722 unless otherwise indicated. No verified author transformation code was found (section 10). For viva purposes, distinguish coverage of the raw data from accuracy of the historical reconstruction.

### 3. Model settings by source

**A** means explicitly reported for the experiment. **B** means recoverable for a particular winner or from displayed results. **C** means a project choice, including a modern default. Table 4 (pp. 1718–1719) is the parameter source. Tables 7–8 are performance summaries. Rounded scores cannot identify unstated parameters.

| Experiment | A. Reported | B. Recoverable | C. Recommendation and consequence |
|---|---|---|---|
| Decision tree | Gini, depth 3, seed 25 | No further parameters | Best splitter, split 2, leaf 1, unweighted classes and installed defaults. Ties or defaults may affect predictions. |
| RF | RF, seed 100 | No tree count or winning settings for this baseline | 100 trees, Gini, unlimited depth, bootstrap, sqrt features, split 2, leaf 1, one worker. Forest size/structure can change scores. Do not transfer the grid winner to this baseline. |
| Grid RF | Tree counts {9,12,15,18,21,24,27}, depth 5–15, minimum leaf 1–4, five folds, accuracy, four jobs | Winner: 24 trees, depth 14, leaf 4, seed 1, split 2, Gini, max features auto. This identifies the winner only. | Use every integer depth and leaf size, fixed seed 1, split 2, Gini and modern sqrt for the search. Bootstrap and one inner worker. A different grid or fold construction can select a different winner. |
| Random RF | Tree range 10–1000, depth 10–110, split {2,5,10}, 50 iterations, five folds, verbosity 2, seed 100 | No winning configuration, candidate spacing or draw distribution supplied | Draw uniformly without replacement over the full Cartesian product of integer ranges. Seed both search and forest at 100, score accuracy, use four outer workers and the forest defaults in section 10. The 50 sampled combinations can differ from the authors'. |
| AdaBoost | Classifier and seed 100 | No base learner, learning rate or ensemble size supplied | Installed depth-one tree default, 50 estimators, learning rate 1.0. Historical boosting behavior remains uncertain. |
| XGBoost | “seed size” 25, one thread and random state 100 | Effective seed and boosting rounds cannot be recovered | Use random_state=100 alone, n_jobs=1, 100 rounds, CPU hist, binary:logistic and locked defaults. Different seeds, boosting settings or versions can change predictions. |
| ROS + XGBoost | Random oversampler, seed 0, shared XGBoost | No further sampler parameters | Parity target, ordinary duplication, no shrinkage. Determines minority multiplicity. |
| RUS + XGBoost | Random undersampler, seed 0, shared XGBoost | No further sampler parameters | Parity target, without replacement. Determines retained majority cases. |
| SMOTE + XGBoost | SMOTE, seed 0, shared XGBoost | Neighbor count and ratio unavailable | Parity target, k=5. Neighborhoods depend on the reconstructed codes. |
| ADASYN + XGBoost | ADASYN, seed 0, shared XGBoost | Neighbor count and ratio unavailable | Parity target, 5 neighbors. Record achieved counts because allocation involves rounding. |
| Borderline-SMOTE2 + XGBoost | Variant 2, seed 0, shared XGBoost | Fig. 10 reveals almost balanced **test** supports only | Select borderline-2 explicitly, parity target, k=5 and m=10. Danger neighborhoods and generated cases may differ. |

All five sampler ratios use the proposed binary “auto” strategy. Both searches use the section 10 fold, tie, refit and dispatch settings. Those details are C except where listed under A. All other unspecified options use the recorded installed-version defaults (C). Run all six baselines and all five sampled XGBoost variants even if our baseline ranking differs.

### 4. One holdout for eleven models

Split the original row IDs **once** at 70:30, seed 100 (p. 1718). Our shuffled, unstratified interpretation reproduces the Fig. 8 supports. Save the ordered indices and verify that all eleven prediction vectors use the identical test IDs and labels. Reserve 31,647 training cases and 13,564 test cases. After the integrity checks, the test set participates only in final inference and scoring.

Every CV training fold fits its own preprocessing pipeline. Only its training observations can supply sampler neighbors, duplicates or retained rows. Validation rows pass through the already fitted transformation and are scored at their original prevalence. The two planned searches have no sampler. Each of the five fixed sampled fits resamples only the full training partition. No validation or test row influences any fit, tuning, threshold or model choice. Final inference transforms the same test features with each frozen pipeline and bypasses its sampler.

Figure 8 has 1,579 yes and 11,985 no. Figure 10 has 11,984 yes and 11,985 no. At the same sensitivity and false-positive rate, increasing the positive prevalence raises precision and can raise F1. Accuracy also weights the two classes differently. Recall and ROC AUC are less directly sensitive to prevalence, but a different mix of examples **within** each class can change them too. Report both populations alongside the metrics. An observed score difference cannot isolate the effect of the sampler. The paper does not establish precisely how Fig. 10's population was built.

### 5. Execution order and approval boundary

On the i5-8365U with 16 GB RAM, run on CPU. First verify schema, boundaries, training-only class supports, nested parameter names and sampler compatibility. After approval, run the fixed decision tree, plain RF, AdaBoost and unsampled XGBoost. These full training runs check the common pipeline at relatively low cost. Follow with ROS, RUS, SMOTE, ADASYN and Borderline-SMOTE2, checking training counts and neighbor-related errors before starting either search. Defer holdout scoring until all settings and fits are final.

Run grid search next, random search last, never concurrently. Grid costs 7 × 11 × 4 × 5 = **1,540 fold fits + 1 refit**. Random search costs 50 × 5 = **250 fold fits + 1 refit**. With nine fixed fits, the full protocol has **1,801 classifier fits**, including the eleven final fitted models. Deep forests near 1,000 trees can dominate CPU and RAM despite the smaller number of random candidates. Four Windows workers can hold separate data and forest copies. Neighbor searches also allocate working memory.

Track elapsed time per experiment, completed candidates/folds from progress output, per-candidate fit times once available, and peak process-tree memory. Use Windows Task Manager or Resource Monitor to watch available RAM, worker CPU and sustained paging. Use measured progress to revise time estimates. If the system repeatedly pages, loses workers or stops advancing, pause, record the last settings, resource readings and exception, and retain completed experiment outputs. Diagnose the failure on training data before any rerun. A lower worker count may relieve memory pressure at a wall-time cost. Fewer draws/folds, smaller ranges, skipping tuning or substituting another search would alter the comparison. **Request student approval before any such change, including concurrency.** No runtime benchmark or reduction is assumed.

**Decision requested.** Approve the ordered duration reconstruction with its three documented differences, the remaining feature dictionary, the C settings and full search budgets, and the common natural-prevalence holdout. Author code or the processed dataset could resolve remaining uncertainties. Assignment 4 alignment still awaits that plan. Phase 3 begins only after student approval.
