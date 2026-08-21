import re
import torch
import joblib

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


# ============================================================
# CONFIGURACION
# ============================================================

MODEL_PATH = "./mentalroberta_mental_health"


# ============================================================
# CARGAR MODELO
# ============================================================

print("Cargando modelo...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)

label_encoder = joblib.load(
    f"{MODEL_PATH}/label_encoder.pkl"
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
    description="API para clasificación de publicaciones en inglés mediante MentalRoBERTa"
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# ESTRUCTURA DE ENTRADA
# ============================================================

class TextRequest(BaseModel):

    text: str


# ============================================================
# FUNCION DE PREDICCION
# ============================================================

def predict(text):

    if not isinstance(text, str):

        raise ValueError(
            "El texto debe ser una cadena de caracteres."
        )

    if not text.strip():

        raise ValueError(
            "El texto introducido esta vacio."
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
    # Tokenizacion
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

        class_name = label_encoder.inverse_transform([i])[0]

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

    except Exception as e:

        return {
            "error": str(e)
        }


# ============================================================
# ENDPOINT DE PRUEBA
# ============================================================

@app.get("/")
def root():

    return {
        "status": "ok",
        "message": "Mental Health MentalRoBERTa API funcionando correctamente."
    }