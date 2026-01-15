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
    image_data = await file.read() # Raw bytes of the uploaded file
    
    if not file.filename.endswith((".jpg",".png",".jpeg")):
        raise TypeError("Please upload an image file.")
    
    image = Image.open(io.BytesIO(image_data)).convert("RGB") # decodes raw bytes into a file like object and convert uploaded image into RGB
    image_np = np.array(image) # returns ndarray (height, width , color channel)
    
    results = model(image_np, CONF_THRESHOLD)
    img = results[0].plot() # returns annotated image array of shappe (H, W , 3)
    
    results_image = Image.fromarray(img) # convers image array into PIL image 
    img_bytes_arr = io.BytesIO() # an in-memory binary buffer
    results_image.save(img_bytes_arr, format='PNG') # raw binary image data
    
    return Response(img_bytes_arr.getvalue(), media_type="image/png") # sends raw bytes as HTTP response that browser will render as image. 