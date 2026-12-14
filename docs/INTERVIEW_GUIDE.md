# Explaining LoanGuard in an interview

LoanGuard is a credit-risk model audit built on LendingClub's historical accepted-loan data. It estimates default risk for synthetic applications and examines the reliability of those estimates.

## One-minute introduction

> LoanGuard estimates default risk using a LightGBM model trained on about 1.35 million resolved LendingClub loans. The served model has a held-out ROC AUC of 0.724, compared with 0.697 using the incumbent grade, sub-grade, and rate. I calibrated the probabilities with isotonic regression and used a validation cost curve to choose a decision cutoff.
>
> Two audit experiments changed how I interpreted the results. Adding fields recorded after origination pushed AUC to almost 1.0, which demonstrated leakage. Giving loans the same 12-month observation window reduced the apparent decline in AUC from 0.024 to 0.013. The Streamlit demo connects those findings to interactive scenarios, and a separate FastAPI service exposes the same scoring engine.

## Architecture and stack

```mermaid
flowchart TD
    CSV["Historical LendingClub CSV"] --> Prep["Clean data, build targets, engineer features"]
    Prep --> Train["Train LightGBM, calibrate, choose cutoff"]
    Prep --> Studies["Benchmark and audit experiments"]
    Train --> Bundle["Verified model bundle"]
    Bundle --> Scorer["Shared Python scorer"]
    Scorer --> Score["Streamlit Score"]
    Scorer --> API["FastAPI scoring service"]
    API --> Telemetry["SQLite or PostgreSQL telemetry"]
    Studies --> Reports["CSV and JSON reports"]
    Reports --> Audit["Streamlit Audit"]
```

| Tool | Role |
|---|---|
| Python, pandas, NumPy, PyArrow | Prepare the raw data and write reusable Parquet datasets. |
| LightGBM and scikit-learn | Train boosted trees, fit a logistic regression baseline, measure performance, and calibrate probabilities. |
| SHAP | Explain individual model predictions in raw log-odds. |
| Streamlit, Altair, HTML/CSS | Render the scenario lab and interactive audit charts. |
| FastAPI, Pydantic, Uvicorn | Validate requests and serve single and batch scoring, sensitivity, simulation, and monitoring. |
| SQLAlchemy, SQLite, PostgreSQL | Record API predictions and request telemetry. SQLite is the local default. Docker Compose uses PostgreSQL. |
| Docker Compose, GitHub Actions, pytest, Ruff | Run the stack and verify code, model behavior, and containers in CI. |

Streamlit loads the shipped bundle directly. FastAPI exposes the shared scorer over HTTP with authentication and telemetry. The raw dataset is required for training and reproduction. The demo runs with tracked artifacts. [Operations guide](OPERATIONS.md)

## From data to inference

1. **Define the target.** The served model treats fully paid loans as negatives and charged-off or defaulted loans as positives. The result is **1,345,350 resolved loans**. The pipeline retains rows with missing feature values. [Data preparation](../src/loanguard/data.py)
2. **Build a feature contract.** Derive values such as loan-to-income and payment-to-monthly-income. A fitted `FeatureSpec` freezes the **46 encoded columns**, including their order and categorical levels. A pre-pricing model would also exclude payment-derived features that incorporate the quoted rate. [Feature engineering](../src/loanguard/features.py)
3. **Train, calibrate, and evaluate.** Use a stratified 70/15/15 split with seed 42. The training partition fits the model. Validation supports early stopping, isotonic calibration, and cutoff selection. The test partition measures performance. The calibrator learns a nondecreasing mapping from the original model estimates to observed default rates. [Training and calibration](../scripts/train_calibrate.py)
4. **Package and serve.** Export the native LightGBM model, calibration lookup table, feature schema, reference profile, and manifest. The scorer verifies artifact hashes and feature order. At runtime, Pydantic validates the application, the feature pipeline calculates values such as the monthly installment, and LightGBM predicts. The lookup table calibrates the probability, and a cached SHAP explainer attributes the score to features. [Model manifest](../processed/manifest.json) · [Scoring code](../src/loanguard/service.py)

## Walk through a live score

Select **Prime** to see a **$10,000 loan at 7% over 36 months**, an estimated default risk of **2.6%**, and a monthly payment of **$308.77**. Then switch to **Borderline (41.6%)** and **Subprime (87.5%)**. Change one input to show how the score and driver chart respond.

Explain the result in three steps. The **probability** comes from the calibrated model. The **explanation** comes from SHAP, which expresses the feature contributions in raw log-odds. The **decision** comes from policy. Streamlit illustrates review from **30.6%** up to the **51%** historical cutoff. FastAPI uses the manifest's **41%–61%** review band and may also route out-of-reference applications to review. [Streamlit decision rule](../ui/sections/score.py) · [API policy](../src/loanguard/policy.py)

Open **Policy lab** and compare cutoffs of **40%** and **50%** on the same 3,000 held-out historical loans. Point out which loans switch approval status and how many of them historically defaulted. Then change loss given default. The estimated cost changes while the approval counts stay fixed because the cutoffs and loan scores stay the same. [Portfolio calculation](../src/loanguard/portfolio.py)

## Questions to prepare for

| Question | What the evidence shows |
|---|---|
| **Did it improve ranking?** | Held-out ROC AUC was **0.724** for the served model, **0.697** for the incumbent scorecard fields, and **0.679** for grade alone. AUC measures how often a randomly chosen defaulted loan ranks above a randomly chosen repaid loan. [Benchmarks](../reports/baselines.csv) |
| **How reliable are the probabilities?** | Mean predicted risk was **20.04%** versus **19.97%** observed. Removing class weighting did most of the work. Isotonic calibration then lowered expected calibration error from **0.00197** to **0.00188**. ECE summarizes gaps between predicted and observed rates across bins. [Calibration](../reports/calibration.csv) |
| **Why 51%?** | The validation curve trades off principal loss on approved defaults and forgone interest on declined loans that repay. **41%–61%** was within 1% of the minimum estimated cost. The **51%** midpoint approved **96.4%** on the test set and lowered modeled costs by **$9.37 million** against approving everyone. The **50%** cutoff had the same test cost. The estimated costs use a pooled loss-given-default assumption of about **62.2%**. [Cost analysis](../reports/decision.json) · [Loss assumption](../reports/data_summary.json) |
| **How did you catch leakage?** | Adding post-origination variables, including total payments and outstanding principal, increased AUC from **0.724 to 0.9995**. The serving feature contract only uses inputs available at the defined scoring point. [Leakage experiment](../reports/leakage_demo.json) |
| **Did performance hold up over time?** | Recent loans that had already resolved were disproportionately loans that ended early. A fixed **12-month** observation window reduced the apparent AUC drop from **0.024 to 0.013**. The study approximates event timing using the last payment date plus three months. Refreshing training with 2015 data recovered about **66%** of the remaining drop on 2016–2017 loans. [Fixed-window validation](../reports/horizon_validation.json) · [Drift diagnosis](../reports/drift_diagnosis.json) |
| **What did you check for fairness?** | The lowest relative approval rates were **0.961** for state and **0.956** for masked ZIP against the audit's **0.80** screen. Those results describe geographic groups at the tested cutoff. Protected-class outcomes are unmeasured. [Geographic screen](../reports/fairness_summary.json) |

For a **backend interview**, explain how the API scores valid batch rows and returns row-level errors for invalid ones. Discuss champion and candidate models, shadow scoring, and explicit promotion and rollback. The API can monitor request volume, score distributions, and feature distribution shifts. Measuring current AUC or calibration requires repayment outcomes. [Batch and shadow scoring](../src/loanguard/service.py) · [Monitoring](../src/loanguard/monitoring.py) · [Model lifecycle](OPERATIONS.md#model-lifecycle)

Close with the next experiment you would run. Train on consistently observed outcomes and test on a newer cohort. The served model uses historical accepted and resolved loans, so its relevance to rejected applicants and future portfolios needs separate evidence. Estimating loss assumptions from training-period data and reserving separate data for calibration and policy tuning would strengthen the evaluation. [Model card](../MODEL_CARD.md)
