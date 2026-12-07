
from pathlib import Path
from io import BytesIO
import json
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from tensorflow import keras

base_dir = Path(__file__).resolve().parent

app = FastAPI()

app.mount(
    "/static",
    StaticFiles(directory=base_dir / "static"),
    name="static"
)

templates = Jinja2Templates(directory=str(base_dir / "templates"))

model = keras.models.load_model(base_dir / "model.keras")

with open(base_dir / "classes.json", "r", encoding="utf-8") as file:
    class_names = json.load(file)

names = {
    "mouse": "Компьютерная мышь",
    "keyboard": "Клавиатура"
}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "result": None,
            "error": None
        }
    )


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    try:
        content = await file.read()

        image = Image.open(BytesIO(content)).convert("RGB")
        image = image.resize((128, 128))

        image_array = np.array(image, dtype=np.float32)
        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(image_array, verbose=0)[0]

        best_index = int(np.argmax(predictions))
        best_class = class_names[best_index]

        details = []

        for index, class_name in enumerate(class_names):
            details.append({
                "name": names.get(class_name, class_name),
                "value": round(float(predictions[index]) * 100, 2)
            })

        details.sort(key=lambda item: item["value"], reverse=True)

        result = {
            "name": names.get(best_class, best_class),
            "confidence": round(float(predictions[best_index]) * 100, 2),
            "details": details
        }

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "result": result,
                "error": None
            }
        )

    except Exception as error:
        print("Ошибка:", error)

        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "result": None,
                "error": "Не удалось обработать изображение. Попробуйте другое фото."
            }
        )
