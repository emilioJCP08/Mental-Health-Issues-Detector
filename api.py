import os
import re
import torch
import joblib

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ============================================================
# CONFIGURACIÓN
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "mentalroberta_mental_health"
)


# ============================================================
# CARGAR MODELO
# ============================================================

print("Cargando modelo...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

label_encoder = joblib.load(
    os.path.join(
        MODEL_PATH,
        "label_encoder.pkl"
    )
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
model.eval()

print("Modelo cargado correctamente.")
print("Device:", device)
print("Clases:", list(label_encoder.classes_))


# ============================================================
# CREAR API
# ============================================================

app = FastAPI(
    title="Mental Health MentalRoBERTa API",
    description=(
        "API local para clasificación de publicaciones "
        "en inglés mediante MentalRoBERTa."
    )
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:9000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ============================================================
# ESTRUCTURA DE ENTRADA
# ============================================================

class TextRequest(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=10000
    )


# ============================================================
# FUNCIÓN DE PREDICCIÓN
# ============================================================

def predict(text):

    if not isinstance(text, str):

        raise ValueError(
            "El texto debe ser una cadena de caracteres."
        )

    if not text.strip():

        raise ValueError(
            "El texto introducido está vacío."
        )

    # --------------------------------------------------------
    # Preprocesamiento
    # --------------------------------------------------------

    text = re.sub(
        r"http\S+|www\S+|https\S+",
        "",
        text
    )

    text = re.sub(
        r"@\w+",
        "",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # --------------------------------------------------------
    # Tokenización
    # --------------------------------------------------------

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=tokenizer.model_max_length
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # --------------------------------------------------------
    # Inferencia
    # --------------------------------------------------------

    with torch.no_grad():

        outputs = model(**inputs)

    # --------------------------------------------------------
    # Probabilidades
    # --------------------------------------------------------

    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    # --------------------------------------------------------
    # Clase predicha
    # --------------------------------------------------------

    predicted_id = torch.argmax(
        probabilities
    ).item()

    predicted_class = label_encoder.inverse_transform(
        [predicted_id]
    )[0]

    # --------------------------------------------------------
    # Probabilidades de todas las clases
    # --------------------------------------------------------

    class_probabilities = {}

    for i in range(len(probabilities)):

        class_name = label_encoder.inverse_transform(
            [i]
        )[0]

        class_probabilities[class_name] = round(
            float(probabilities[i]),
            6
        )

    # --------------------------------------------------------
    # Confianza
    # --------------------------------------------------------

    confidence = round(
        float(probabilities[predicted_id]),
        6
    )

    # --------------------------------------------------------
    # Resultado
    # --------------------------------------------------------

    return {
        "prediction": predicted_class,
        "confidence": confidence,
        "probabilities": class_probabilities
    }


# ============================================================
# ENDPOINT PRINCIPAL
# ============================================================

@app.post("/predict")
def predict_endpoint(request: TextRequest):

    try:

        result = predict(request.text)

        return result

    except ValueError as e:

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Error interno al realizar la predicción."
        )


# ============================================================
# ENDPOINT DE SALUD
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# ============================================================
# PÁGINA PRINCIPAL
# ============================================================

@app.get("/")
def root():

    return FileResponse(
        os.path.join(
            BASE_DIR,
            "index.html"
        )
    )