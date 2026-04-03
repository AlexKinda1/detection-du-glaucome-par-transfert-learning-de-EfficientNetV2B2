from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel

app = FastAPI(title="Glaucoma Detection API")


class PredictionResponse(BaseModel):
    label: str
    confidence: float


@app.get("/")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    # Chargement et prétraitement d'image à implémenter
    return {"label": "glaucoma", "confidence": 0.85}
