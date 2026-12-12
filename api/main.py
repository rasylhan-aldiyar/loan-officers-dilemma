"""FastAPI scoring service.  Run:  uvicorn api.main:app --port 8000
MODEL_VERSION env var overrides models/registry.json (used for rollback)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, HTTPException

from lod.config import MODELS
from lod.log import get_logger
from lod.model import ModelBundle, current_version
from lod.schema import EXAMPLE, Applicant, Health, Prediction

log = get_logger("api")
app = FastAPI(title="Loan Officer's Dilemma — credit scoring API", version="1.0.0",
              description="ACADEMIC PROTOTYPE for ML II coursework — not a real banking approval system. "
                          "Scores an applicant. The API never refuses automatically: a low score is "
                          "routed to human review. No sex or marital-status field is accepted.")
_bundle: ModelBundle | None = None


def get_bundle() -> ModelBundle | None:
    global _bundle
    if _bundle is None:
        try:
            _bundle = ModelBundle(os.getenv("MODEL_VERSION") or current_version(MODELS))
            log.info("loaded model %s", _bundle.version)
        except Exception as e:  # noqa: BLE001 — reported through /health
            log.error("model load failed: %s", e)
            _bundle = None
    return _bundle


@app.get("/health", response_model=Health)
def health():
    b = get_bundle()
    return Health(status="ok" if b else "degraded", model_version=b.version if b else None, model_loaded=b is not None)


@app.post("/predict", response_model=Prediction,
          openapi_extra={"requestBody": {"content": {"application/json": {"example": EXAMPLE}}}})
def predict(applicant: Applicant):
    b = get_bundle()
    if b is None:
        raise HTTPException(503, "model not loaded")
    try:
        res = b.predict([applicant.model_dump()])[0]
    except Exception as e:  # noqa: BLE001
        log.exception("prediction failed")
        raise HTTPException(500, "prediction failed") from e
    # log the decision only — no applicant attributes are written to logs
    log.info("predict version=%s decision=%s p=%.3f segment=%s", res["model_version"], res["decision"],
             res["probability_good"], res["segment_name"])
    return res
