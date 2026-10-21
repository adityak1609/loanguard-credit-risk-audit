# Running and operating LoanGuard

## Local services

Use Python 3.14. Install `requirements.txt` and `requirements-dev.txt` in a virtual
environment. Start the API with `python -m uvicorn loanguard.api:app --app-dir src`
and the UI in another terminal with `streamlit run streamlit_app.py`.

The UI defaults to `API_URL=http://127.0.0.1:8000`. Native processes read environment
variables; they do not automatically load `.env`. Without keys the native local
demo is unauthenticated. SQLite logs live in ignored `runtime/predictions.db`.

For Docker, copy `.env.example` to `.env`, replace the three placeholder values,
then run `docker compose up --build`. Use random alphanumeric values so the database
password is safe inside a URL. The UI is at localhost:8501 and API docs at
localhost:8000/docs. The API requires the configured `X-API-Key`; monitoring also
requires `X-Monitoring-Key`. PostgreSQL data persists in the named `telemetry`
volume across container replacements. Back up this volume before deleting it.

## Render setup

1. Create a Render Blueprint from this repository and `render.yaml`. The file
   configures two paid Starter web services; review current pricing in the dashboard.
   Increase API memory if representative batch workloads exceed its limit.
2. Supply an external PostgreSQL `DATABASE_URL` for the API, with TLS as required
   by the database provider. Do not use ephemeral SQLite on a hosted service.
3. Set the app's `API_URL` to the API's HTTPS URL. The Blueprint shares the generated
   API key with the app. Keep the separately generated monitoring key for operators.
4. Verify the API's `/health`, then use `/docs` with the API key to call `/predict`.
5. Create the GitHub `production` environment. Set repository/environment variables:
   `DEPLOY_ENABLED=true`, `RENDER_API_SERVICE_ID`, `RENDER_APP_SERVICE_ID`,
   `API_URL`, and `APP_URL`. Add secrets `RENDER_API_TOKEN` and
   `LOANGUARD_API_KEY` (the API's generated key).
6. A main-branch push runs lint/tests, builds both containers, checks real predictions
   with PostgreSQL, and deploys that exact Git SHA through Render's API. The workflow
   waits for each deployment, checks the API's serving revision, scores a real
   application, and checks Streamlit health. Render autodeploy is disabled so it
   cannot race the quality gate. Without `DEPLOY_ENABLED`, deployment is skipped.

This repository contains deployment configuration; committing it does not provision
a database or activate hosted services. The former Streamlit Community Cloud app
needs Python 3.14 plus `API_URL` and `API_KEY` configured as environment variables
(or a compatible secrets-to-environment setup) before using this API-based version.
Do not advertise the former link as a verified deployment of this release.

References: [Render Blueprint fields](https://render.com/docs/blueprint-spec),
[deploy a specific commit](https://api-docs.render.com/reference/create-deploy).

## API and telemetry

- `GET /health`: database readiness, active model version, serving revision.
- `GET /model-info`: metrics, manifest, training ranges, schema, example.
- `POST /predict`: validated application, calibrated probability, decision, SHAP reasons.
- `POST /predict/batch`: JSON rows; invalid rows have independent errors.
- `GET /predict/template` and `POST /predict/batch/csv`: CSV template and ZIP results.
- `POST /sensitivity`: original/smaller loan/alternative term at the same grade and rate.
- `POST /portfolio/simulate`: historical sample or model-expected uploaded book.
- `GET /audit`: historical research reports.
- `GET /monitoring`: aggregate volume, scores, training-reference PSI, geographic screen.

Request bodies are limited to 2 MiB and batches to 1,000 rows. Rate limits are
per API key per process (default 120 requests/minute), so the UI shares one quota.
Use a gateway/distributed limiter before scaling to multiple workers. Monitoring
summarizes at most the latest 10,000 prediction and request records in its time window.
It excludes simulations and sensitivity traffic from input drift and geographic
screens. It has no repayment labels and cannot measure live predictive accuracy.

Prediction logs contain supplied application inputs and scores. Keep public demos
synthetic; control database access, backups, and retention for real data. Successful
scores require persisted prediction logs. HTTP logs omit input bodies and secrets.
Health checks are excluded from request-volume logs. The database schema currently
uses additive table creation; future schema changes need explicit migrations.

## Model lifecycle

Serving loads native LightGBM and JSON calibration, verifies all artifact hashes,
and creates one SHAP explainer per loaded model version. Historical pickles remain
only for reproducibility and offline bundle creation; never load untrusted pickles.

```bash
python scripts/manage_models.py status
python scripts/retrain_candidate.py --data processed/loans.parquet --version candidate-v2
python scripts/manage_models.py register --manifest models/candidates/candidate-v2/manifest.json
python scripts/manage_models.py shadow --version candidate-v2
python scripts/manage_models.py promote --version candidate-v2
python scripts/manage_models.py rollback
python scripts/manage_models.py shadow --version off
```

Review the candidate's `evaluation.md`, calibration, validation costs, vintage
performance and geographic analysis before promotion. Registration and promotion
are explicit operator actions. A shadow failure is recorded without changing the
champion response. Registry writes are atomic and locally locked; this is a
single-instance demo registry, not a distributed model registry.

For local running services, registry changes take effect on the next request.
For Render, package reviewed candidate files under a tracked immutable release
directory, update the registry in Git, and deploy. Candidate scratch folders are
ignored and not copied into the default Docker image; add approved release paths
to Dockerfile and .dockerignore before deployment. Shell edits inside an ephemeral
container will be lost. Use a Git revert and the deploy pipeline to persist a
hosted rollback across redeploys.

The monthly `Candidate evaluation` workflow is disabled until `RETRAIN_ENABLED=true`.
Configure secrets `TRAINING_DATA_URL` (HTTPS prepared Parquet) and
`TRAINING_DATA_SHA256`. It verifies data, trains in an isolated directory, compares
candidate and champion on the same holdout, and opens a report in the Actions summary
with a downloadable candidate artifact. It never registers or promotes automatically.
Repeated evaluation on the original historical holdout is not evidence of better
performance on future applicants.

## Interpretation

The served three-way policy uses the validation cost curve's within-1% band:
approve below its lower cutoff, review inside the band, decline at/above the upper
cutoff. Review effectiveness is unmeasured. SHAP reasons describe model associations
in raw log-odds, not causal explanations or calibrated percentage-point changes.
The simulator explores a binary policy, labels observed versus model-expected costs,
and optimizes on the displayed sample. Its savings are neither realized profit nor
a reproduction of the full-test $9.37M research result.
