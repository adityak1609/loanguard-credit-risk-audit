# LoanGuard: A Credit-Risk Model Audit

![LoanGuard Score workspace with a model snapshot, scenario presets, and the Prime loan’s default risk](docs/img/loanguard-1280.png)

[![CI](https://github.com/adityak1609/loanguard-credit-risk-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/adityak1609/loanguard-credit-risk-audit/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)

**[Open the public demo](https://adityak1609.github.io/loanguard-credit-risk-audit/)** ·
**[Run the full application](#run-the-app)** · **[Deploy and operate](docs/OPERATIONS.md)** ·
**[Read the model card](MODEL_CARD.md)** ·
**[See the technical details](TECHNICAL.md)** ·
**[Interview walkthrough](docs/INTERVIEW_GUIDE.md)**

LoanGuard is an audit of a credit-default model trained on more than 1.35 million
LendingClub loans. The goal is not simply to produce a high score. It is to check
whether the score is honest, usable, and reproducible. The application includes
live synthetic scoring, a side-by-side policy lab, seven interactive audit
findings, and a method guide. The separate FastAPI service supports assessment,
batch scoring, portfolio simulation, and monitoring.

[Watch the API walkthrough](docs/demo.gif)

```mermaid
flowchart LR
    User[Streamlit workspace] --> Model[Native LightGBM + calibration + cached SHAP]
    User --> Reports[Historical audit + sample portfolio]
    API[FastAPI + shared validation] --> Service[Scoring service]
    Registry[Versioned manifest + hashes] --> Service
    Service --> Model[Native LightGBM + calibration + cached SHAP]
    Service --> DB[(PostgreSQL telemetry)]
    DB --> Monitoring[PSI + geographic screen]
    Monitoring --> API
    Reports --> API
    Candidate[Scheduled candidate evaluation] --> Review[Human review]
    Review --> Registry
```

The GIF is a rendered API walkthrough, not a browser recording. The new hosted
deployment requires configuration described in the operations guide.

## Results in 10 seconds

On the 201,803-loan test set, the cost-based policy approves 96.4% of applications
and reduces estimated loss by **$9.37 million compared with approving everyone**.
That estimate depends on the loss assumptions described below; it is not a claim
of real-world profit.

| Result | Plain-English meaning |
|---|---|
| Honest test AUC: **0.724** | The model ranks risky loans reasonably well; 0.5 is random and 1.0 is perfect. |
| Leaky test AUC: **0.9995** | Near-perfect public results on this dataset can come from using information recorded after the loan outcome. |
| Calibration error: **0.002** | Predicted default probabilities closely match observed default rates. |
| Estimated savings: **$9.37M** | The selected threshold lowers estimated loss versus approving every test application. |
| Corrected temporal drop: **0.013 AUC** | About half of the apparent performance decline was caused by biased sampling; a smaller real decline remains. |
| Geographic proxy audit | No state or masked-ZIP group crossed the four-fifths screening threshold. |

## What the audit found

### The original probabilities were too high

Class weighting made the model's risk estimates look roughly three times larger
than they should have. Removing the weighting fixed most of the problem. Isotonic
calibration is retained as a final safety layer.

### AUC above 0.95 was leakage, not better modeling

Fields such as total payments, remaining principal, and last payment amount are
recorded after a loan starts performing. Adding them raises AUC from **0.724 to
0.9995**, but makes the model impossible to use for a new application.

### The first temporal test was biased

Later loans had less time to reach a final status. Filtering only to completed or
defaulted loans therefore over-selected early defaults. A fixed 12-month observation
window recovered more than 400,000 loans and reduced the apparent AUC decline from
**0.024 to 0.013**.

A follow-up test found that refreshing the model on 2015 data raised its 2016–2017
AUC from **0.712 to 0.720**, recovering about two-thirds of the remaining decline.
The evidence points to model staleness in borrower signals rather than missing bureau
fields or a simple change in grade mix.

### The decision threshold is an economic choice

The best threshold is not automatically 0.5. LoanGuard chooses it by comparing the
estimated cost of approving a default with the interest lost by rejecting a good
loan. The near-optimal range is broad, so the project reports a range instead of
pretending one exact cutoff is certain.

### Geography is monitored, not used for prediction

`addr_state` and masked `zip_code` are excluded from the model. They are used only
for a lightweight disparity screen. This is useful monitoring, but it is not a legal
fairness assessment because the dataset has no protected-class labels.

## What makes this project different

- Training and serving use the same saved `FeatureSpec`, preventing silent column
  or category mismatches.
- Post-origination fields are explicitly separated and tested as leakage.
- Evaluation covers ranking, probability calibration, financial cost, and time drift.
- The repository includes automated tests, linting, CI, a model card, and tracked
  result files.
- The README reports negative and contradictory findings instead of hiding them.

## Run the app

The trained artifacts are included. Use Python 3.14 and start the workspace directly:

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

```bash
python -m uvicorn loanguard.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Open the workspace at **http://localhost:8501**. The second command starts the
optional API, with documentation at **http://localhost:8000/docs**. The workspace
loads the verified bundle directly and uses the historical cost cutoff with a
labelled illustrative review band. The API has its own serving policy and logs.

Open **Policy lab** to compare two approval cutoffs on the same 3,000 held-out
historical loans. Change either cutoff to see how many approvals switch and how
many of those loans actually defaulted. Adjust loss given default to see how the
estimated cost changes. The comparison uses historical outcomes and modeled costs.

For [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy),
select `streamlit_app.py` and Python 3.14. The workspace uses tracked artifacts
and reports. To add the optional input reference ranges, run
`python scripts/export_ui_stats.py` and commit `reports/ui_input_ranges.json`.

### Run with Docker

Copy `.env.example` to `.env`, replace the placeholder secrets, then run:

```bash
docker compose up --build
```

This starts the API, Streamlit and PostgreSQL with a persistent volume.
See [operations](docs/OPERATIONS.md) for Render setup, API keys, monitoring,
candidate evaluation, shadow scoring, promotion and rollback commands.

## Reproduce the analysis

Download `accepted_2007_to_2018Q4.csv` from the
[LendingClub dataset on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
and place it in the repository root.

```bash
python scripts/prepare_data.py
python scripts/run_baselines.py
python scripts/train_calibrate.py
python scripts/build_serving_bundle.py
python scripts/temporal_validation.py
python scripts/horizon_validation.py
python scripts/drift_diagnosis.py
python scripts/leakage_demo.py
python scripts/fairness_audit.py
```

All experiments use seed `42`. Generated summaries are stored in `reports/`.

## Tests and CI

```bash
pip install -r requirements-dev.txt
pytest
ruff check src scripts tests ui streamlit_app.py
```

The test suite covers feature engineering, train/serve parity, leakage guards,
target construction, calibration, cost-threshold math, drift utilities, and fairness
reporting, native-model parity, HTTP validation, batch errors, telemetry persistence,
registry rollback, and Streamlit pages. GitHub Actions runs lint/tests, builds the
containers and smoke-tests API/UI with PostgreSQL. Once configured, main-branch
updates deploy the tested revision to Render and smoke-test the live endpoints.

## Repository guide

| Path | Purpose |
|---|---|
| `src/loanguard/` | Reusable data, feature, model, evaluation, drift, and fairness code |
| `scripts/` | Reproducible experiment entry points |
| `tests/` | Unit tests for the main contracts and calculations |
| `reports/` | Tracked outputs supporting the reported results |
| `processed/` | Small serving artifacts; large Parquet files are ignored |
| `MODEL_CARD.md` | Intended use, limitations, performance, and fairness notes |
| `TECHNICAL.md` | Full methodology and design decisions |

## Important limitations

- This is a portfolio and research project, not a production underwriting system.
- The served model still uses a resolved-loan target with known survivorship bias;
  the fixed-window target is used to study that limitation.
- The $9.37M estimate changes when loss-given-default or rejection-cost assumptions
  change.
- The fairness check uses geography as a proxy and cannot establish demographic or
  regulatory fairness.
- Historical accepted loans do not represent applicants LendingClub rejected.

See [MODEL_CARD.md](MODEL_CARD.md) for the complete use boundary and
[TECHNICAL.md](TECHNICAL.md) for the full analysis.

MIT licensed. See [LICENSE](LICENSE).
