
"""
Quick Test - Predict DR from a Single Image
Use this to test individual images quickly
"""
import torch
from torchvision import models, transforms
from PIL import Image
import sys
import os

# DR severity levels
DR_LEVELS = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

def load_model(model_path='best_dr_model.pth'):
    """Load the trained model"""
    model = models.efficientnet_b0(pretrained=False)
    in_features = model.classifier[1].in_features
    model.classifier[1] = torch.nn.Linear(in_features, 5)
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Train the model first: python train_model.py")
        return None
    
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model

def predict_image(image_path, model):
    """Predict DR severity for a single image"""
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    img_tensor = transform(image).unsqueeze(0)
    
    # Predict
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        confidence, predicted = torch.max(probabilities, 0)
    
    return predicted.item(), confidence.item(), probabilities.numpy()

def main():
    """Main function"""
    if len(sys.argv) < 2:
        print("Usage: python test_single_image.py <path_to_image>")
        print("\nExample:")
        print("  python test_single_image.py image.jpeg")
        print("  python test_single_image.py 'D:\\images\\retina_scan.jpg'")
        return
    
    image_path = sys.argv[1]
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"❌ Error: Image not found: {image_path}")
        return
    
    print("=" * 60)
    print("  DIABETIC RETINOPATHY - SINGLE IMAGE PREDICTION")
    print("=" * 60)
    print(f"\n📷 Image: {image_path}")
    
    # Load model
    print("🤖 Loading model...")
    model = load_model()
    if model is None:
        return
    
    # Predict
    print("🔍 Analyzing image...")
    predicted_class, confidence, probabilities = predict_image(image_path, model)
    
    # Display results
    print("\n" + "=" * 60)
    print("  PREDICTION RESULTS")
    print("=" * 60)
    print(f"\n🎯 Predicted Class: {DR_LEVELS[predicted_class]}")
    print(f"✅ Confidence: {confidence * 100:.2f}%")
    
    print(f"\n📊 All Class Probabilities:")
    print("-" * 60)
    for i, (level, prob) in enumerate(zip(DR_LEVELS, probabilities)):
        bar = "█" * int(prob * 50)
        indicator = " ← PREDICTED" if i == predicted_class else ""
        print(f"{level:<20} {prob*100:5.2f}% {bar}{indicator}")
    
    print("=" * 60)
    print("\n⚠️  Disclaimer: This is not a medical diagnosis")
    print()

if __name__ == '__main__':
    main()
