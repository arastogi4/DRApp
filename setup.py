
#!/usr/bin/env python3
"""
Quick Start Script for Diabetic Retinopathy Detection
Helps set up the project structure and checks dependencies
"""
import os
import sys

def check_dependencies():
    """Check if required packages are installed"""
    print("🔍 Checking dependencies...")
    
    required_packages = {
        'fastapi': 'FastAPI',
        'torch': 'PyTorch',
        'cv2': 'OpenCV',
        'PIL': 'Pillow',
        'mediapipe': 'MediaPipe',
        'pandas': 'Pandas',
        'numpy': 'NumPy'
    }
    
    missing = []
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - NOT FOUND")
            missing.append(name)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    print("\n✅ All dependencies installed!\n")
    return True

def create_directories():
    """Create necessary directories"""
    print("📁 Creating project directories...")
    
    directories = ['static', 'templates', 'models']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"  ✓ {directory}/")
    
    print()

def check_model():
    """Check if trained model exists"""
    print("🤖 Checking for trained model...")
    
    if os.path.exists('best_dr_model.pth'):
        print("  ✓ Model found: best_dr_model.pth")
        return True
    elif os.path.exists('final_dr_model.pth'):
        print("  ✓ Model found: final_dr_model.pth")
        print("  ℹ️  Renaming to best_dr_model.pth...")
        os.rename('final_dr_model.pth', 'best_dr_model.pth')
        return True
    else:
        print("  ✗ No trained model found")
        print("\n⚠️  You need to train the model first!")
        print("Steps:")
        print("  1. Prepare your dataset (see README.md)")
        print("  2. Edit train_model.py with your dataset paths")
        print("  3. Run: python train_model.py")
        print()
        return False

def main():
    """Main setup function"""
    print("=" * 60)
    print("  DIABETIC RETINOPATHY DETECTION - QUICK START")
    print("=" * 60)
    print()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Check model
    model_exists = check_model()
    
    # Final instructions
    print("=" * 60)
    
    if model_exists:
        print("🚀 READY TO GO!")
        print("\nTo start the server:")
        print("  python app.py")
        print("\nThen open: http://localhost:8000")
    else:
        print("⏸️  SETUP INCOMPLETE")
        print("\nNext steps:")
        print("  1. Train your model: python train_model.py")
        print("  2. Start the server: python app.py")
    
    print("=" * 60)
    print()

if __name__ == "__main__":
    main()
