from fastapi import FastAPI, UploadFile, File
import numpy as np
import tensorflow as tf
from PIL import Image
import io
from tensorflow import keras
from fastapi.middleware.cors import CORSMiddleware


# CIFAR-10 class names, in order as in tf.keras.datasets.cifar10
class_names = np.array([
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
])


# Load your trained Keras model (.h5)
model = keras.models.load_model('app/cifar10_model.h5')

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "CIFAR10 CNN Model API"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Accepts an image upload, preprocesses for CIFAR10 CNN,
    and returns the predicted class.
    """
    # Read and decode image
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((32, 32))  # CIFAR-10 uses 32x32 images
    img_array = np.asarray(img) / 255.0  # normalize to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)  # batch axis

    # Model prediction
    predictions = model.predict(img_array)
    predicted_class_idx = np.argmax(predictions, axis=1)[0]
    predicted_class = class_names[predicted_class_idx]

    return {"predicted_class": predicted_class}
