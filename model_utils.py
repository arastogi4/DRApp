
"""
Model utilities for eye detection and diabetic retinopathy prediction
"""
import torch
import cv2
import numpy as np
from PIL import Image
import io
from torchvision import models, transforms
import mediapipe as mp

# Initialize MediaPipe Face Mesh for eye detection
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# DR severity levels
DR_LEVELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

def get_model():
    """Load the trained EfficientNet model"""
    model = models.efficientnet_b0(pretrained=False)
    
    # Modify classifier for 5 classes
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, 5)
    
    # Load trained weights
    try:
        model.load_state_dict(torch.load('best_dr_model.pth', map_location='cpu'))
        print("✓ Model loaded successfully")
    except FileNotFoundError:
        print("⚠ Warning: Model weights not found. Using untrained model.")
        print("  Train the model first using train_model.py")
    
    model.eval()
    return model

def preprocess_image(image):
    """Preprocess image for model input"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def crop_image_from_gray(img, tol=7):
    """Remove black borders from retinal images"""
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
            img1 = img[:, :, 0][np.ix_(mask.any(1), mask.any(0))]
            img2 = img[:, :, 1][np.ix_(mask.any(1), mask.any(0))]
            img3 = img[:, :, 2][np.ix_(mask.any(1), mask.any(0))]
            img = np.stack([img1, img2, img3], axis=-1)
        return img

def apply_clahe(img):
    """Apply CLAHE enhancement to improve contrast"""
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    enhanced = cv2.merge((cl, a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)

def detect_and_extract_eyes(image_array):
    """
    Detect eyes from a face image using MediaPipe
    Returns: list of eye regions (numpy arrays)
    """
    rgb_image = cv2.cvtColor(image_array, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_image)
    
    eyes = []
    
    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = image_array.shape
            
            # MediaPipe eye landmark indices
            # Left eye: 33, 133, 157, 158, 159, 160, 161, 246
            # Right eye: 362, 263, 387, 386, 385, 384, 398, 466
            
            # Get left eye region
            left_eye_indices = [33, 133, 157, 158, 159, 160, 161, 246]
            left_eye_points = [(int(face_landmarks.landmark[i].x * w), 
                               int(face_landmarks.landmark[i].y * h)) 
                              for i in left_eye_indices]
            
            # Get right eye region
            right_eye_indices = [362, 263, 387, 386, 385, 384, 398, 466]
            right_eye_points = [(int(face_landmarks.landmark[i].x * w), 
                                int(face_landmarks.landmark[i].y * h)) 
                               for i in right_eye_indices]
            
            # Extract eye regions with padding
            for eye_points in [left_eye_points, right_eye_points]:
                x_coords = [p[0] for p in eye_points]
                y_coords = [p[1] for p in eye_points]
                
                x_min, x_max = max(0, min(x_coords) - 20), min(w, max(x_coords) + 20)
                y_min, y_max = max(0, min(y_coords) - 20), min(h, max(y_coords) + 20)
                
                eye_region = image_array[y_min:y_max, x_min:x_max]
                
                if eye_region.size > 0:
                    eyes.append(eye_region)
    
    return eyes

def predict_dr(image_bytes, model):
    """
    Predict diabetic retinopathy from image bytes
    Args:
        image_bytes: bytes of the uploaded image
        model: trained PyTorch model
    Returns:
        dict with prediction results
    """
    # Load image
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    image_array = np.array(image)
    
    # Try to detect eyes from face
    eyes = detect_and_extract_eyes(image_array)
    
    if len(eyes) == 0:
        # No eyes detected, treat entire image as retinal scan
        print("No face/eyes detected - processing as retinal image")
        eye_to_analyze = image_array
    else:
        # Use the first detected eye (or you could analyze both)
        print(f"✓ Detected {len(eyes)} eye(s)")
        eye_to_analyze = eyes[0]
    
    # Preprocess the eye region
    # Apply retinal image preprocessing
    eye_processed = crop_image_from_gray(eye_to_analyze)
    eye_processed = apply_clahe(eye_processed)
    
    # Convert to PIL Image
    eye_pil = Image.fromarray(eye_processed)
    
    # Preprocess for model
    input_tensor = preprocess_image(eye_pil)
    
    # Predict
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
        
        predicted_class = predicted.item()
        confidence_score = confidence.item()
    
    return {
        "level": DR_LEVELS[predicted_class],
        "confidence": f"{confidence_score * 100:.1f}%",
        "class_index": predicted_class,
        "probabilities": {
            DR_LEVELS[i]: f"{probabilities[0][i].item() * 100:.1f}%" 
            for i in range(5)
        },
        "eyes_detected": len(eyes)
    }

def detect_eyes_opencv(image_array):
    """
    Alternative: Detect eyes using OpenCV Haar Cascades
    Less accurate but doesn't require MediaPipe
    """
    gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
    
    # Load Haar Cascade
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )
    
    eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)
    
    eye_regions = []
    for (x, y, w, h) in eyes:
        eye_region = image_array[y:y+h, x:x+w]
        eye_regions.append(eye_region)
    
    return eye_regions
