from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import cv2
import mediapipe as mp
import base64

app = FastAPI()

# Mount /static for CSS/JS/images
app.mount("/static", StaticFiles(directory="static"), name="static")

# Jinja2 templates
templates = Jinja2Templates(directory="templates")


# === RATTHACHAT'S APTOS PREPROCESSING FUNCTIONS ===
def crop_image_from_gray(img, tol=7):
    """Applies adaptive threshold to remove black borders."""
    if img.ndim == 2:
        mask = img > tol
        return img[np.ix_(mask.any(1), mask.any(0))]
    elif img.ndim == 3:
        gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mask = gray_img > tol

        check_shape = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))].shape[0]
        if check_shape == 0:
            return img
        else:
            img = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))]
            img = np.stack([img, img, img], axis=-1)
        return img


def circle_crop(img):
    """Creates circular crop around retina center."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (int(w / 2), int(h / 2)), min(h, w) // 2, 255, -1)
    img = cv2.bitwise_and(img, img, mask=mask)
    return img


def clahe_enhancement(img):
    """CLAHE Contrast Limited Adaptive Histogram Equalization."""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    enhanced = cv2.merge((cl, a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)


# Global model and face mesh
model = None
mp_face_mesh = mp.solutions.face_mesh
face_mesh = None


@app.on_event("startup")
async def startup():
    global model, face_mesh
    # Load your trained DR model (EfficientNet or similar)
    model = tf.keras.models.load_model("model.h5")
    face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...)):
    global model, face_mesh

    # Read and convert image
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    original_img = np.array(image)

    # === APTOS PREPROCESSING PIPELINE ===
    # 1. Crop black borders
    img_processed = crop_image_from_gray(original_img)

    # 2. Circle crop retina
    img_processed = circle_crop(img_processed)

    # 3. CLAHE enhancement
    img_processed = clahe_enhancement(img_processed)

    # 4. Resize for EfficientNet
    img_resized = cv2.resize(img_processed, (224, 224))
    img_array = img_resized.astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # === EFFICIENTNET PREDICTION ===
    pred = model.predict(img_array, verbose=0)[0]
    stages = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    top_idx = int(np.argmax(pred))
    top_stage = stages[top_idx]
    confidence = float(np.max(pred) * 100.0)

    # === EYE DETECTION (optional, just for feedback) ===
    eye_results = face_mesh.process(cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR))
    eye_detected = eye_results.multi_face_landmarks is not None

    # === ENCODE IMAGES FOR DISPLAY ===
    # Original
    _, orig_buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(original_img, cv2.COLOR_RGB2BGR)
    )
    orig_b64 = base64.b64encode(orig_buffer).decode()

    # Preprocessed
    _, proc_buffer = cv2.imencode(
        ".jpg", cv2.cvtColor(img_processed, cv2.COLOR_RGB2BGR)
    )
    proc_b64 = base64.b64encode(proc_buffer).decode()

    return templates.TemplateResponse(
        "result.html",
        {
            "request": request,
            "stage": top_stage,
            "confidence": f"{confidence:.1f}",
            "confidence_raw": confidence,
            "eye_detected": eye_detected,
            "original_b64": orig_b64,
            "processed_b64": proc_b64,
            "probabilities": pred.tolist(),
        },
    )

