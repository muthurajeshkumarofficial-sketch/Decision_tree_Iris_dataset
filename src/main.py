"""
This is the main entry point for the application that allows users to predict and interact with the 

users with the FASTAPI application 

"""



import logging
from contextlib import asynccontextmanager
from pathlib import Path
import uvicorn 

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware




from src.predictor import Predictor
from src.schemas import IrisInput, IrisPrediction, ModelInfo

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("iris-api")

MODEL_PATH = Path("src/data/model_v1.joblib")
METADATA_PATH = Path("src/data/metadata.json")

predictor: Predictor | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    logger.info("Loading model from %s", MODEL_PATH)
    predictor = Predictor(MODEL_PATH, METADATA_PATH)
    logger.info("Model loaded. accuracy=%.4f", predictor.metadata["accuracy"])
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Iris Classifier API",
    description="Decision Tree classifier served over FastAPI, trained on the Iris dataset.",
    version="1.0.0",
    lifespan=lifespan,
)


# Defining the CORS layer 

cors=app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["GET","POST"],
    allow_headers=["*"]

)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": predictor is not None and predictor.is_ready()}


@app.get("/model-info", response_model=ModelInfo)
def model_info():
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return predictor.metadata


@app.post("/predict", response_model=IrisPrediction)
def predict(payload: IrisInput):
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    label, confidence = predictor.predict(payload.to_list())
    logger.info("Prediction request: input=%s -> %s (%.3f)", payload.to_list(), label, confidence)

    return IrisPrediction(class_name=label, confidence=confidence)



if __name__=="__main__":

    uvicorn.run("src.main:app", host="0.0.0.0", port=1011)