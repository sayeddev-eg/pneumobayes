from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.model_loader import ModelManager


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ModelManager.instance().get_bundle()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="PneumoBayes CDSS API",
        description="Clinical Decision Support System combining DenseNet121 Grad-CAM and Sequential Bayesian Inference.",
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
            "docs_url": "/docs",
        }

    return app


app = create_app()
