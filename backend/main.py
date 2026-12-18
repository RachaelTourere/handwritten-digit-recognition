import os
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException,
    Form,
)

from fastapi.middleware.cors import CORSMiddleware

from starlette.concurrency import run_in_threadpool

from backend.model_service import ModelService

from backend.preprocessing import (
    preprocess_image,
    MAX_FILE_SIZE,
)


model_service = ModelService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_service.load_models()

    yield


app = FastAPI(
    title="PatternLab API",
    description=(
        "Interactive handwritten digit recognition "
        "and comparative machine learning analysis."
    ),
    version="1.1.0",
    lifespan=lifespan,
)


allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

production_origins = os.getenv("ALLOWED_ORIGINS", "")

allowed_origins.extend(
    origin.strip()
    for origin in production_origins.split(",")
    if origin.strip()
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "application": "PatternLab",
        "project": "Handwritten Digit Recognition",
        "version": "1.1.0",
        "status": "online",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_ready": model_service.is_ready(),
        "available_models": (
            len(model_service.get_models())
            if model_service.is_ready()
            else 0
        ),
    }


@app.get("/api/models")
def available_models():
    return {
        "default_model": "cnn",
        "models": model_service.get_models(),
    }


@app.post("/api/predict")
async def predict_digit(
    file: UploadFile = File(...),
    model: str = Form("cnn"),
):
    try:
        if not model_service.is_ready():
            raise HTTPException(
                status_code=503,
                detail="The prediction models are unavailable.",
            )

        image_bytes = await file.read(MAX_FILE_SIZE + 1)

        processed_image = await run_in_threadpool(
            preprocess_image,
            image_bytes,
        )

        result = await run_in_threadpool(
            model_service.predict,
            processed_image,
            model,
        )

        result["processed_image"] = (
            processed_image.tolist()
        )

        return result

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from None

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected prediction error occurred.",
        ) from None

    finally:
        await file.close()


@app.post("/api/compare")
async def compare_models(
    file: UploadFile = File(...),
):
    try:
        if not model_service.is_ready():
            raise HTTPException(
                status_code=503,
                detail="The prediction models are unavailable.",
            )

        image_bytes = await file.read(MAX_FILE_SIZE + 1)

        processed_image = await run_in_threadpool(
            preprocess_image,
            image_bytes,
        )

        result = await run_in_threadpool(
            model_service.compare_all,
            processed_image,
        )

        result["processed_image"] = (
            processed_image.tolist()
        )

        return result

    except HTTPException:
        raise

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from None

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An unexpected comparison error occurred.",
        ) from None

    finally:
        await file.close()