"""FastAPI serving layer for the trained order-intelligence models."""

from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.support_assistant import answer_with_details
from guardrails.input_guard import check_prompt_injection, moderate_harmful_content
from guardrails.output_guard import sanitize_output
from guardrails.retrieval_guard import REFUSAL_TEXT
from mlops.monitoring import PREDICTION_ENDPOINTS, record_prediction
from src.features import MODEL_FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
ETA_MODEL_PATH = MODEL_DIR / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = MODEL_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODEL_DIR / "cancel_threshold.json"
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"


class OrderPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_ts: str = Field(min_length=19, max_length=19)
    restaurant_id: int = Field(strict=True, gt=0)
    city: str = Field(min_length=1)
    items: int = Field(strict=True, ge=1)
    order_value_inr: float = Field(ge=0)
    distance_km: float | None = Field(default=None, gt=0)
    rider_load: float | None = Field(default=None, ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str = Field(min_length=1)
    promo_used: int = Field(strict=True, ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def validate_order_timestamp(cls, value: str) -> str:
        try:
            parsed = datetime.strptime(value, TIMESTAMP_FORMAT)
        except ValueError as error:
            raise ValueError(
                f"order_ts must match {TIMESTAMP_FORMAT}"
            ) from error
        if parsed.strftime(TIMESTAMP_FORMAT) != value:
            raise ValueError(f"order_ts must match {TIMESTAMP_FORMAT}")
        return value

    @field_validator("city", "payment_mode")
    @classmethod
    def validate_nonempty_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value


class SupportQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)

    @field_validator("question")
    @classmethod
    def validate_nonempty_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be empty")
        return value


class ETAPredictionResponse(BaseModel):
    eta_minutes: float
    model_version: str


class CancelRiskResponse(BaseModel):
    cancel_probability: float
    flag: bool
    threshold: float
    model_version: str


class SupportResponse(BaseModel):
    answer: str
    refused: bool
    sources: list[dict[str, Any]]
    guardrail_decisions: dict[str, Any]


@dataclass(frozen=True)
class RuntimeModels:
    eta_pipeline: Any
    cancel_pipeline: Any
    cancel_threshold: float
    cancel_positive_class_index: int
    eta_model_version: str
    cancel_model_version: str


def _model_version(path: Path, label: str) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return f"{label}-{digest[:12]}"


def _verify_feature_pipeline(pipeline: Any, label: str) -> None:
    if not getattr(pipeline, "steps", None):
        raise RuntimeError(f"{label} artifact is not a fitted pipeline")
    first_name, transformer = pipeline.steps[0]
    kw_args = getattr(transformer, "kw_args", None)
    if (
        first_name != "features"
        or getattr(transformer, "func", None) is not build_features
        or not isinstance(kw_args, dict)
        or "freq_counts" not in kw_args
    ):
        raise RuntimeError(
            f"{label} pipeline must start with the training build_features transformer"
        )


def _load_runtime_models() -> RuntimeModels:
    for path in (ETA_MODEL_PATH, CANCEL_MODEL_PATH, CANCEL_THRESHOLD_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required serving artifact is missing: {path}")

    eta_pipeline = joblib.load(ETA_MODEL_PATH)
    cancel_pipeline = joblib.load(CANCEL_MODEL_PATH)
    _verify_feature_pipeline(eta_pipeline, "ETA")
    _verify_feature_pipeline(cancel_pipeline, "Cancellation")

    threshold_data = json.loads(CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = float(threshold_data["threshold"])
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("Saved cancellation threshold must be between 0 and 1")

    classes = np.asarray(getattr(cancel_pipeline, "classes_", []))
    positive_indices = np.flatnonzero(classes == 1)
    if len(positive_indices) != 1:
        raise ValueError("Cancellation pipeline must expose exactly one positive class 1")

    return RuntimeModels(
        eta_pipeline=eta_pipeline,
        cancel_pipeline=cancel_pipeline,
        cancel_threshold=threshold,
        cancel_positive_class_index=int(positive_indices[0]),
        eta_model_version=_model_version(ETA_MODEL_PATH, "eta"),
        cancel_model_version=_model_version(CANCEL_MODEL_PATH, "cancel"),
    )


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncGenerator[None, None]:
    application.state.runtime_models = _load_runtime_models()
    yield


app = FastAPI(
    title="Zomato Order Intelligence Platform",
    version="1.0.0",
    lifespan=lifespan,
)


def _runtime_models(request: Request) -> RuntimeModels:
    runtime = getattr(request.app.state, "runtime_models", None)
    if not isinstance(runtime, RuntimeModels):
        raise HTTPException(status_code=503, detail="Models are not loaded")
    return runtime


def _request_frame(payload: OrderPredictionRequest) -> pd.DataFrame:
    frame = pd.DataFrame([payload.model_dump()])
    for column in ("order_value_inr", "distance_km", "rider_load"):
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def _request_latency_ms(request: Request) -> float:
    started_at = getattr(request.state, "started_at", None)
    if started_at is None:
        raise RuntimeError("Request timing middleware did not record a start time")
    return max(0.0, (time.perf_counter() - float(started_at)) * 1000.0)


def _record_prediction_error(request: Request) -> None:
    endpoint = request.url.path
    runtime = getattr(request.app.state, "runtime_models", None)
    if endpoint == "/predict/eta":
        model_version = (
            runtime.eta_model_version if isinstance(runtime, RuntimeModels) else "unavailable"
        )
    elif endpoint == "/predict/cancel-risk":
        model_version = (
            runtime.cancel_model_version if isinstance(runtime, RuntimeModels) else "unavailable"
        )
    else:
        raise ValueError(f"Not a prediction endpoint: {endpoint}")
    record_prediction(
        endpoint=endpoint,
        model_version=model_version,
        prediction=None,
        confidence=None,
        latency_ms=_request_latency_ms(request),
        error=True,
    )


@app.middleware("http")
async def start_request_timer(request: Request, call_next: Any) -> Any:
    request.state.started_at = time.perf_counter()
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def log_prediction_validation_error(
    request: Request, error: RequestValidationError
) -> Any:
    if request.url.path in PREDICTION_ENDPOINTS:
        _record_prediction_error(request)
    return await request_validation_exception_handler(request, error)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Zomato Order Intelligence Platform API"}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info(request: Request) -> dict[str, Any]:
    runtime = _runtime_models(request)
    feature_names = list(MODEL_FEATURES)
    return {
        "models": {
            "eta": {
                "name": "Delivery time regressor",
                "version": runtime.eta_model_version,
                "features": feature_names,
            },
            "cancel-risk": {
                "name": "Cancellation risk classifier",
                "version": runtime.cancel_model_version,
                "features": feature_names,
                "positive_class": 1,
                "positive_class_meaning": "order cancelled",
            },
        }
    }


@app.post("/predict/eta", response_model=ETAPredictionResponse)
def predict_eta(
    payload: OrderPredictionRequest, request: Request
) -> ETAPredictionResponse:
    runtime = _runtime_models(request)
    try:
        prediction = float(runtime.eta_pipeline.predict(_request_frame(payload))[0])
    except ValueError as error:
        _record_prediction_error(request)
        raise HTTPException(status_code=422, detail=str(error)) from error
    if not math.isfinite(prediction):
        record_prediction(
            endpoint=request.url.path,
            model_version=runtime.eta_model_version,
            prediction=None,
            confidence=None,
            latency_ms=_request_latency_ms(request),
            error=True,
        )
        raise RuntimeError("ETA model returned a non-finite prediction")
    record_prediction(
        endpoint=request.url.path,
        model_version=runtime.eta_model_version,
        prediction=prediction,
        confidence=None,
        latency_ms=_request_latency_ms(request),
    )
    return ETAPredictionResponse(
        eta_minutes=prediction,
        model_version=runtime.eta_model_version,
    )


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
def predict_cancel_risk(
    payload: OrderPredictionRequest, request: Request
) -> CancelRiskResponse:
    runtime = _runtime_models(request)
    try:
        probabilities = runtime.cancel_pipeline.predict_proba(
            _request_frame(payload)
        )[0]
    except ValueError as error:
        _record_prediction_error(request)
        raise HTTPException(status_code=422, detail=str(error)) from error
    probability = float(probabilities[runtime.cancel_positive_class_index])
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        record_prediction(
            endpoint=request.url.path,
            model_version=runtime.cancel_model_version,
            prediction=None,
            confidence=None,
            latency_ms=_request_latency_ms(request),
            error=True,
        )
        raise RuntimeError("Cancellation model returned an invalid probability")
    cancel_flag = probability >= runtime.cancel_threshold
    record_prediction(
        endpoint=request.url.path,
        model_version=runtime.cancel_model_version,
        prediction=probability,
        confidence=max(probability, 1.0 - probability),
        latency_ms=_request_latency_ms(request),
        cancel_flag=cancel_flag,
    )
    return CancelRiskResponse(
        cancel_probability=probability,
        flag=cancel_flag,
        threshold=runtime.cancel_threshold,
        model_version=runtime.cancel_model_version,
    )


@app.post("/support/ask", response_model=SupportResponse)
def support_ask(payload: SupportQuestion) -> SupportResponse:
    injection = check_prompt_injection(payload.question)
    moderation = moderate_harmful_content(payload.question)

    input_refused = bool(injection["combined_blocked"])
    content_refused = moderation["action"] == "block"
    if input_refused:
        raw_answer = REFUSAL_TEXT
        sources: list[dict[str, Any]] = []
        retrieval_decision: dict[str, Any] = {
            "applied": False,
            "refused": True,
            "reason": "input_prompt_injection",
        }
        refused = True
    elif content_refused:
        raw_answer = moderation["response"]
        sources = []
        retrieval_decision = {
            "applied": False,
            "refused": True,
            "reason": "harmful_content",
        }
        refused = True
    elif moderation["action"] == "support":
        raw_answer = moderation["response"]
        sources = []
        retrieval_decision = {
            "applied": False,
            "refused": False,
            "reason": "supportive_self_harm_response",
        }
        refused = False
    else:
        details = answer_with_details(payload.question)
        raw_answer = str(details["answer"])
        sources = details["sources"]
        retrieval_decision = {
            "applied": True,
            "similarity": details["similarity"],
            "threshold": details["threshold"],
            "retriever": details["retriever"],
            "refused": details["refused"],
            "reason": details["refusal_reason"],
        }
        refused = bool(details["refused"])

    final_answer = sanitize_output(raw_answer)
    safe_sources = []
    sources_modified = False
    for source in sources:
        safe_text = sanitize_output(str(source["text"]))
        sources_modified = sources_modified or safe_text != source["text"]
        safe_sources.append({**source, "text": safe_text})

    return SupportResponse(
        answer=final_answer,
        refused=refused,
        sources=safe_sources,
        guardrail_decisions={
            "input_guard": {
                "keyword_detected": injection["keyword_detected"],
                "level2_detected": injection["level2_detected"],
                "blocked": input_refused,
                "content_action": moderation["action"],
                "content_blocked": content_refused,
            },
            "retrieval_guard": retrieval_decision,
            "output_guard": {
                "applied": True,
                "answer_modified": final_answer != raw_answer,
                "source_modified": sources_modified,
            },
        },
    )