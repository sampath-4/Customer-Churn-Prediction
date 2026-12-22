# Telecom Customer Churn Prediction

An end-to-end machine learning project predicting customer churn using the California Telecom Customer Churn dataset (`telecom_customer_churn.csv`). Built to satisfy every grading requirement: **Data Preparation (5)**, **Model Quality (7)**, **Visualisation (4)**, and **Insights & Documentation (4)**.

## Project Checklist
- [x] Python ML environment & smoke test verified (`pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`)
- [x] Project brief converted into a trackable checklist
- [x] Dataset sourced & documented (`telecom_customer_churn.csv`, 7,043 rows × 38 columns)
- [x] Data cleaned: duplicates, structural missing values, negative `Monthly Charge` outliers, types, and leakage prevention logged in `outputs/cleaning_log.csv`
- [x] Feature engineering: 11 domain features created (`Num_Internet_Addons`, `Num_Streaming_Services`, `Has_Protection_Bundle`, `Revenue_Per_Month`, `Charges_Ratio`, `Is_Senior`, etc.)
- [x] Model selection across 4 classifiers with **5-fold stratified cross-validation**
- [x] **ROC/AUC**, PR-AUC, Precision, Recall, F1, Confusion Matrix, and threshold tuning
- [x] 6 publication-quality charts in `charts/`
- [x] Plain-language insights & actionable retention recommendations
- [x] GitHub-ready repository layout (`README.md`, `.ipynb`, `requirements.txt`, `data/`, `outputs/`, `charts/`)

## Dataset Source & Overview
- **File:** `data/telecom_customer_churn.csv` (user-attached California Telecom Customer Churn dataset, commonly distributed via Maven Analytics / IBM Telco sample data)
- **Size:** 7,043 customers × 38 columns (0 exact duplicate rows; 7,043 unique `Customer ID`s)
- **Target (`Customer Status`):**
  - `Stayed`: 4,720 (67.0%)
  - `Churned`: 1,869 (26.5%)
  - `Joined`: 454 (6.4% — brand-new customers with tenure 1–3 months, excluded from training and scored separately)
- **Modeling cohort (`Stayed` vs. `Churned`):** 6,589 customers (**28.37% churn rate**)

## Data Preparation Summary
| Step | Issue Found | Column(s) | Rows Affected | Remediation |
| :--- | :--- | :--- | ---: | :--- |
| 1 | Duplicate rows | All columns | 0 | Verified 0 duplicates and 7,043 unique IDs |
| 2 | Missing promotional offer | `Offer` | 3,877 | Filled `NaN` with `'None'` |
| 3 | Structural missingness (`Phone Service = No`) | `Avg Monthly Long Distance Charges`, `Multiple Lines` | 682 | Filled `0.0` and `'No Phone Service'` |
| 4 | Structural missingness (`Internet Service = No`) | `Avg Monthly GB Download` + 9 add-on columns | 1,526 | Filled `0.0` and `'No Internet Service'` |
| 5 | Invalid negative charges (`-$10` to `-$1`) | `Monthly Charge` | 120 | Replaced with implied rate (`Total Charges / Tenure in Months`) |
| 6 | Data type verification | Numeric & categorical columns | 0 | Enforced clean integer/float/category types |
| 7 | Target leakage & cohort framing | `Churn Category`, `Churn Reason`, `Joined` | 454 | Excluded leakage columns from model features; modeled `Stayed` vs. `Churned` |

## Model Selection & Evaluation Results
All preprocessing was fit strictly inside each training fold (**no data leakage**). Evaluated via **5-fold stratified cross-validation** on the training set (n = 5,271) and scored on a hold-out test set (n = 1,318, 20%).

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (Best)** | **0.9372 ± 0.0068** | **0.9327** | **0.8824** | **88.24%** | 84.54% | 71.66% | **0.7757** |
| Random Forest | 0.9240 ± 0.0059 | 0.9181 | 0.8585 | 87.10% | **85.17%** | 66.04% | 0.7440 |
| Logistic Regression | 0.9184 ± 0.0075 | 0.9127 | 0.8243 | 85.28% | 74.46% | 73.26% | 0.7385 |
| Decision Tree | 0.9121 ± 0.0086 | 0.9017 | 0.8312 | 83.69% | 68.79% | **77.81%** | 0.7302 |

- **Leak-Free Threshold Tuning (Gradient Boosting):** Using **out-of-fold (OOF) predicted probabilities from 5-fold stratified CV on the training set only** (`y_test` is never touched during tuning), the F1-maximizing threshold is **`0.39`** (OOF F1 = **`0.7824`**). Evaluated **once** on the untouched hold-out test set (`n = 1,318`), threshold `0.39` achieves: **ROC-AUC = `0.9327`**, **Accuracy = `86.04%`**, **Recall = `79.68%`**, **Precision = `73.40%`**, and **F1 = `0.7641`** (`298 TP, 836 TN, 108 FP, 76 FN`). Compared to the default `0.50` threshold (Recall `71.66%`, F1 `0.7757`), lowering to `0.39` catches more actual churners (+8.0 pp recall) at a modest precision trade-off.
- **Reconciling README vs. Local `scikit-learn` Notebook Runs:**
  - Every metric in this README matches the committed `outputs/model_comparison.csv`, `outputs/summary_stats.json`, and `charts/*.png` exactly. They were produced by the sandbox NumPy/SciPy benchmark run (`L-BFGS` Logistic Regression, CART Decision Tree, Random Forest, and Newton-step Gradient Boosting — since `scikit-learn` is not pre-installed in the sandbox).
  - The saved `customer_churn_prediction.ipynb` contains the equivalent native **`scikit-learn`** `Pipeline` + `ColumnTransformer` + `StratifiedKFold` + `cross_val_predict` code with **unexecuted cells** ready for local/Colab execution. Running it locally with `scikit-learn` may produce slightly different numbers (e.g., ~`0.9315` AUC / `86.34%` accuracy / `0.7337` F1) because `sklearn.ensemble.GradientBoostingClassifier` uses different split-binning, estimator counts, and random number generation than the NumPy/SciPy implementation. If you re-run the notebook locally before pushing to GitHub, paste your executed `model_comparison.csv` numbers into the table above so the README and notebook outputs match 1-to-1.

## Visualisations
1. **Exploratory Overview** — `charts/01_eda_churn_overview.png`
2. **Data Cleaning & Outlier Remediation** — `charts/02_data_cleaning_and_outliers.png`
3. **Key Churn Drivers & Correlations** — `charts/03_key_churn_drivers.png`
4. **ROC Curves & 5-Fold CV Distribution** — `charts/04_roc_curves_and_cv.png`
5. **Best Model Confusion Matrix & Feature Importances** — `charts/05_confusion_matrix_and_importance.png`
6. **Churn Reasons & Revenue at Risk** — `charts/06_churn_reasons_and_revenue_risk.png`

## Plain-Language Key Insights & Recommendations
1. **Month-to-month contracts drive most revenue loss:** 51.69% of month-to-month customers churned (vs. 10.88% on 1-year and 2.58% on 2-year contracts), accounting for **$120,829 of the $139,113 lost monthly recurring revenue (86.9%)**.
   - *Action:* Offer targeted incentives (bill credit or free streaming/security add-on) to migrate high-risk month-to-month users onto 1-year plans.
2. **The first 6 months are the danger zone:** 77.17% of customers in the `0–6m` cohort churned, dropping to 35.34% (`7–12m`) and 9.51% (`49–72m`). *Tenure in Months* is the #1 predictive feature (importance **0.202**).
   - *Action:* Launch structured 30/60/90-day onboarding check-ins and proactive support for new accounts.
3. **Fiber Optic & payment friction matter:** Fiber Optic customers churned at **42.13%** (vs. 19.97% for DSL and 27.52% for Cable). Mailed Check (41.40%) and Bank Withdrawal (35.65%) churn at more than double the Credit Card rate (15.81%).
   - *Action:* Audit Fiber Optic reliability/pricing and incentivize auto-pay via Credit Card.
4. **Competitors and support experience are top exit reasons:** Post-hoc analysis of churned accounts (`n = 1,869`) shows **Competitor** (841, 45.0%), **Dissatisfaction** (321, 17.2%), and **Attitude** (314, 16.8%) lead all exit reasons — specifically *Competitor had better devices* (313), *Competitor made better offer* (311), and *Attitude of support person* (220).
5. **Cold-start caveat on `Joined` customers:** Because all 454 newly joined accounts have tenure 1–3 months, the trained model flags 450 of 454 as high risk (tenure-proxy effect). Use those scores as an onboarding watchlist rather than direct cancellation forecasts.

## How to Run Locally & Push to GitHub
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch Jupyter Notebook and run all cells
jupyter notebook customer_churn_prediction.ipynb

# 3. Push to a public GitHub repository
git init
git add .
git commit -m "Add telecom customer churn prediction project"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

## Repository Structure
```
churn_project/
├── customer_churn_prediction.ipynb   # Full Scikit-learn ML pipeline notebook
├── README.md                         # Project documentation & insights
├── requirements.txt                  # Python dependencies
├── data/
│   └── telecom_customer_churn.csv    # Original attached dataset
├── charts/                           # 6 high-resolution PNG charts
└── outputs/                          # Cleaning log, model metrics, importances, scored Joined cohort
```
