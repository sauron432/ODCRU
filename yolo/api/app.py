from fastapi import FastAPI, File, UploadFile
from fastapi.responses import Response
import numpy as np
import io
from ultralytics import YOLO
from PIL import Image

from src.config import *

model = YOLO(RESULTS_DIR / "train/weights/best.pt")

app = FastAPI(title="Sentiment Analysis API")

@app.get("/")
def check():
    return {'status':'Up and running!!!'}

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    image_data = await file.read()
    if not file.filename.endswith((".jpg",".png",".jpeg")):
        raise TypeError("Please upload an image file.")
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    image_np = np.array(image)
    results = model(image_np)
    img = results[0].plot()
    results_image = Image.fromarray(img)
    img_bytes_arr = io.BytesIO()
    results_image.save(img_bytes_arr, format='PNG')
    # asd asd ad
    return Response(img_bytes_arr.getvalue(), media_type="image/png") 