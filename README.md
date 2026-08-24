# Mental Health MentalRoBERTa Predictor

Proyecto desarrollado como parte del Trabajo Fin de Máster (TFM).

La aplicación utiliza un modelo MentalRoBERTa para clasificar textos escritos en inglés en
una de las siguientes categorías:

- Anxiety
- Bipolar
- Depression
- Normal
- Personality_disorder
- Stress
- Suicidal

## Funcionamiento

La aplicación está desarrollada mediante:

- Python
- FastAPI
- Uvicorn
- PyTorch
- Hugging Face Transformers
- scikit-learn
- HTML, CSS y JavaScript

El sistema funciona localmente mediante una API desarrollada con FastAPI y una interfaz web.

## Ejecución local

### 1. Crear un entorno virtual

Se recomienda utilizar Python 3.12.

### 2. Instalar las dependencias e iniciar la API

```bash
pip install -r requirements.txt
uvicorn api:app --host 127.0.0.1 --port 8000
```
### 3. Abrir la aplicación

Una vez iniciada la API, abrir en el navegador:
http://127.0.0.1:8000/

## Modelo

El modelo MentalRoBERTa utilizado en el proyecto se encuentra en la carpeta:
mentalroberta_mental_health/

Los archivos necesarios son:

- config.json
- label_encoder.pkl
- model.safetensors
- tokenizer_config.json
- tokenizer.json
- training_args.bin

## Advertencia

El sistema tiene finalidad exclusivamente académica y experimental.

Las predicciones generadas por el modelo se basan en patrones lingüísticos aprendidos y no
constituyen un diagnóstico clínico ni sustituyen la evaluación de un profesional de la
salud.

## Limitaciones

La aplicación está diseñada para ejecutarse localmente. No se ha realizado un despliegue
público de la API debido a las implicaciones asociadas al alojamiento de un modelo de
tamaño considerable y al control del acceso a un servicio de inferencia público.