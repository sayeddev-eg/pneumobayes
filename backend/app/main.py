from __future__ import annotations

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.config import CLINICAL_DISCLAIMER
from app.core.model_loader import ModelManager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bundle = ModelManager.instance().get_bundle()
    if not bundle.is_trained_weights:
        msg = (
            bundle.load_error
            or "Trained DenseNet121 weights are missing or failed to load. Refusing to serve untrained predictions."
        )
        logger.critical("PneumoBayes startup aborted: %s", msg)
        print(f"CRITICAL: PneumoBayes startup aborted: {msg}", file=sys.stderr)
        raise RuntimeError(f"PneumoBayes startup aborted: {msg}")
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="PneumoBayes CDSS API",
        description=(
            "Research prototype combining DenseNet121 Grad-CAM and sequential Bayesian inference. "
            f"{CLINICAL_DISCLAIMER}"
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    @app.get("/", tags=["Root"])
    def root():
        bundle = ModelManager.instance().get_bundle()
        return {
            "service": "PneumoBayes // CDSS v1.0",
            "model": bundle.model_name,
            "is_trained_weights": bundle.is_trained_weights,
            "disclaimer": CLINICAL_DISCLAIMER,
            "docs_url": "/docs",
        }

    return app


app = create_app()
