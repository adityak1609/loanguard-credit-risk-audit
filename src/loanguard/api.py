"""FastAPI transport. All model work is delegated to ScoringService."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import secrets
import threading
import time
import uuid
import zipfile
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, Security, UploadFile
from fastapi.responses import JSONResponse, Response
from fastapi.security import APIKeyHeader
from starlette.concurrency import run_in_threadpool

from .config import ROOT
from .policy import POLICY_INFO, SCORE_BAND_REASON, review_cause
from .schemas import (
    EXAMPLE, BatchRequest, LoanApplication, Prediction, SensitivityRequest, SimulationRequest,
)
from .service import ScoringService
from .storage import Store

MAX_BODY = 2 * 1024 * 1024
api_header = APIKeyHeader(name="X-API-Key", auto_error=False)
monitor_header = APIKeyHeader(name="X-Monitoring-Key", auto_error=False)


class JsonFormatter(logging.Formatter):
    def format(self, record):
        data = {"timestamp": self.formatTime(record), "level": record.levelname,
                "message": record.getMessage()}
        for key in ("request_id", "path", "status", "duration_ms", "model_version"):
            if hasattr(record, key):
                data[key] = getattr(record, key)
        if record.exc_info:
            data["error_type"] = record.exc_info[0].__name__
        return json.dumps(data)


logger = logging.getLogger("loanguard")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD"):
            return await self.app(scope, receive, send)
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            body.extend(message.get("body", b""))
            if len(body) > MAX_BODY:
                return await JSONResponse({"detail": "Request exceeds 2 MiB"}, 413)(scope, receive, send)
            if not message.get("more_body", False):
                break
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            return await receive()
        await self.app(scope, replay, send)


def csv_safe(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def csv_text(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: csv_safe(value) for key, value in row.items()})
    return stream.getvalue()


def create_app(registry_path=None, database_url=None, api_key=None, monitoring_key=None, rate_limit=None):
    registry_path = Path(registry_path or os.getenv("MODEL_REGISTRY", ROOT / "models/registry.json"))
    database_url = database_url or os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'runtime/predictions.db'}")
    api_key = api_key if api_key is not None else os.getenv("API_KEY", "")
    monitoring_key = monitoring_key if monitoring_key is not None else os.getenv("MONITORING_API_KEY", api_key)
    rate_limit = int(rate_limit if rate_limit is not None else os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
    if os.getenv("APP_ENV") == "production" and (not api_key or not monitoring_key):
        raise RuntimeError("Production requires API_KEY and MONITORING_API_KEY")
    buckets = defaultdict(deque)
    bucket_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        store = Store(database_url)
        app.state.service = ScoringService(registry_path, store)
        app.state.store = store
        yield
        store.engine.dispose()

    app = FastAPI(title="LoanGuard API", version="1.1.0", lifespan=lifespan,
                  description="Historical credit-risk research demo. Policy decisions are illustrative.")
    app.add_middleware(BodyLimit)

    @app.middleware("http")
    async def audit(request, call_next):
        request.state.request_id = str(uuid.uuid4())
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("request_failed", extra={"request_id": request.state.request_id})
            response = JSONResponse({"detail": "Service unavailable; retry or contact the operator."}, 503)
        elapsed = (time.perf_counter() - started) * 1000
        if request.url.path != "/health":
            try:
                await run_in_threadpool(app.state.store.request, request.state.request_id,
                                        request.url.path, response.status_code, elapsed)
            except Exception:
                logger.exception("request_log_failed")
            logger.info("http_request", extra={
                "request_id": request.state.request_id, "path": request.url.path,
                "status": response.status_code, "duration_ms": round(elapsed, 2),
            })
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    def authorize(request: Request, key: str | None = Security(api_header)):
        if api_key and (not key or not secrets.compare_digest(key, api_key)):
            raise HTTPException(401, "Invalid API key")
        if rate_limit:
            identity = hashlib.sha256((key or request.client.host).encode()).hexdigest()
            now = time.monotonic()
            with bucket_lock:
                # Expire stale identities to bound memory for unauthenticated local demos.
                for item in list(buckets):
                    if not buckets[item] or buckets[item][-1] <= now - 60:
                        del buckets[item]
                bucket = buckets[identity]
                while bucket and bucket[0] <= now - 60:
                    bucket.popleft()
                if len(bucket) >= rate_limit:
                    raise HTTPException(429, "Rate limit exceeded", headers={"Retry-After": "60"})
                bucket.append(now)

    protected = [Depends(authorize)]

    @app.get("/health")
    def health():
        app.state.store.ping()
        bundle = app.state.service.bundle()
        return {"status": "ok", "model_version": bundle.manifest["model_version"],
                "policy_version": POLICY_INFO["version"],
                "revision": os.getenv("APP_REVISION", os.getenv("RENDER_GIT_COMMIT", "local"))}

    @app.get("/model-info", dependencies=protected)
    def model_info():
        manifest = app.state.service.bundle().manifest
        return {**manifest, "request_schema": LoanApplication.model_json_schema(), "example": EXAMPLE,
                "decision_policy": POLICY_INFO,
                "limits": {"batch_rows": 1000, "body_bytes": MAX_BODY},
                "monitoring_requires_key": bool(monitoring_key)}

    @app.post("/predict", response_model=Prediction, dependencies=protected)
    def predict(application: LoanApplication, request: Request):
        return app.state.service.score([application], request.state.request_id)[0]

    @app.post("/predict/batch", dependencies=protected)
    def batch(payload: BatchRequest, request: Request):
        return app.state.service.batch(payload.rows, request.state.request_id)

    @app.get("/predict/template", dependencies=protected)
    def template():
        return Response(csv_text([EXAMPLE], list(EXAMPLE)), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="loan-template.csv"'})

    @app.post("/predict/batch/csv", dependencies=protected)
    def batch_csv(request: Request, file: UploadFile = File(...)):
        data = file.file.read(MAX_BODY + 1)
        if len(data) > MAX_BODY:
            raise HTTPException(413, "CSV exceeds 2 MiB")
        try:
            reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")), strict=True)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError("CSV needs unique named columns")
            rows = []
            for row in reader:
                if None in row:
                    raise ValueError("CSV contains extra unnamed fields")
                rows.append({k: v for k, v in row.items() if v not in ("", None)})
                if len(rows) > 1000:
                    raise HTTPException(413, "CSV exceeds 1000 rows")
        except (UnicodeError, csv.Error, ValueError) as exc:
            raise HTTPException(422, str(exc)) from exc
        if not rows:
            raise HTTPException(422, "CSV contains no data rows")
        # Coerce numeric CSV cells through the same Pydantic contract.
        for row in rows:
            if "term_months" in row:
                try:
                    row["term_months"] = int(row["term_months"])
                except (ValueError, TypeError):
                    pass
        result = app.state.service.batch(rows, request.state.request_id)
        scored = []
        for output in result["results"]:
            cause = review_cause(output)
            reasons = [reason["message"] for reason in output["policy"]["reasons"]]
            if cause == "score_band":
                reasons = [SCORE_BAND_REASON]
            top_reason = reasons[0] if reasons else (
                output["drivers"][0]["reason"] if output["drivers"] else ""
            )
            scored.append({**rows[output["row"] - 1], "row": output["row"], **{
                name: output[name] for name in ("probability", "risk_band", "decision", "model_version",
                                                "assessment_status", "model_decision", "model_risk_band")
            }, "policy_version": output["policy"]["version"],
                "review_required": output["policy"]["requires_review"],
                "review_cause": cause,
                "review_reasons": " | ".join(reasons),
                "top_reason": top_reason,
                "warnings": " | ".join(output["warnings"])})
        errors = [{"row": e["row"], "errors": " | ".join(
            f"{detail['field']}: {detail['message']}" for detail in e["errors"]
        )} for e in result["errors"]]
        fields = list(EXAMPLE) + ["application_id", "addr_state", "zip_code", "row", "probability",
                                 "risk_band", "decision", "model_version", "assessment_status",
                                 "model_decision", "model_risk_band", "policy_version", "review_required",
                                 "review_cause", "review_reasons", "top_reason", "warnings"]
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("scored.csv", csv_text(scored, fields))
            archive.writestr("errors.csv", csv_text(errors, ["row", "errors"]))
            archive.writestr("summary.json", json.dumps({
                "total": result["total"], "scored": result["scored"], "invalid": len(errors),
                "flagged_for_review": result["flagged_for_review"],
                "review_breakdown": result["review_breakdown"],
                "note": "Probability and model_* columns are diagnostic only for reference-check reviews "
                        "(review_required is true).",
                "row_numbering": "1-based data rows, excluding the CSV header",
            }))
        return Response(buffer.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="loan-results.zip"'})

    @app.post("/sensitivity", dependencies=protected)
    def sensitivity(payload: SensitivityRequest, request: Request):
        original = payload.application.model_dump()
        reduced = {**original, "loan_amnt": max(1, original["loan_amnt"] * payload.amount_multiplier)}
        alternative = {**original, "term_months": 60 if original["term_months"] == 36 else 36}
        applications = [LoanApplication.model_validate(r) for r in (original, reduced, alternative)]
        outputs = app.state.service.score(applications, request.state.request_id, "sensitivity")
        return {"note": "Model sensitivity, not causal advice. Grade and interest rate remain fixed; "
                        "an actual lender may reprice a different amount or term.",
                "scenarios": [{"scenario": label, **output} for label, output in zip(
                    ["Current application", "Smaller loan", "Alternative term"], outputs)]}

    @app.post("/portfolio/simulate", dependencies=protected)
    def portfolio(payload: SimulationRequest, request: Request):
        return app.state.service.portfolio(payload.rows, payload.lgd,
                                           payload.rejection_cost_multiplier, request.state.request_id)

    @app.get("/monitoring", dependencies=protected)
    def monitoring(days: int = Query(30, ge=1, le=365),
                   min_group_size: int = Query(30, ge=5, le=10000),
                   key: str | None = Security(monitor_header)):
        if monitoring_key and (not key or not secrets.compare_digest(key, monitoring_key)):
            raise HTTPException(403, "Monitoring requires the operator key")
        return app.state.service.monitoring(days, min_group_size)

    @app.get("/audit", dependencies=protected)
    def audit_reports():
        import pandas as pd
        reports = ROOT / "reports"
        csv_names = ["calibration", "reliability_calibrated", "reliability_weighted",
                     "temporal_per_year", "baselines", "fairness_addr_state", "fairness_zip_code"]
        data = {name: json.loads(pd.read_csv(reports / f"{name}.csv").to_json(orient="records"))
                for name in csv_names}
        for name in ("leakage_demo", "fairness_summary", "decision", "horizon_validation"):
            data[name] = json.loads((reports / f"{name}.json").read_text())
        comparison = reports / "model_comparison.json"
        data["model_comparison"] = json.loads(comparison.read_text()) if comparison.exists() else None
        data["note"] = "Historical audit reports describe the original research run, not necessarily the active model."
        return data

    return app


app = create_app()
