
"""
Test the Trained Diabetic Retinopathy Model
Evaluates model performance on the test set and generates detailed metrics
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    cohen_kappa_score
)
import matplotlib.pyplot as plt
import seaborn as sns

class DRDataset(Dataset):
    """Dataset for Diabetic Retinopathy images"""
    def __init__(self, image_dir, labels_csv, transform=None):
        self.image_dir = image_dir
        self.transform = transform
        
        # Load labels from CSV
        self.labels_df = pd.read_csv(labels_csv)
        self.labels_dict = dict(zip(self.labels_df['image'], self.labels_df['level']))
        self.image_names = list(self.labels_dict.keys())
        
        # Verify images exist
        valid_images = []
        for img_name in self.image_names:
            img_path = os.path.join(image_dir, f"{img_name}.jpeg")
            if os.path.exists(img_path):
                valid_images.append(img_name)
        
        self.image_names = valid_images
        print(f"✓ Loaded {len(self.image_names)} test images")
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        img_path = os.path.join(self.image_dir, f"{img_name}.jpeg")
        
        image = Image.open(img_path).convert('RGB')
        label = self.labels_dict[img_name]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, img_name

def load_model(model_path='best_dr_model.pth'):
    """Load the trained model"""
    print(f"\n🤖 Loading model from {model_path}...")
    
    model = models.efficientnet_b0(pretrained=False)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 5)
    
    # Load weights
    if not os.path.exists(model_path):
        print(f"❌ Error: Model file not found: {model_path}")
        print("Please train the model first using: python train_model.py")
        return None
    
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    print("✓ Model loaded successfully")
    
    return model

def test_model(model, test_loader, device):
    """Test the model and collect predictions"""
    print("\n🔍 Running model evaluation...")
    
    all_preds = []
    all_labels = []
    all_probs = []
    all_images = []
    
    model.eval()
    with torch.no_grad():
        for images, labels, img_names in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            outputs = model(images)
            
            # Get probabilities and predictions
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_images.extend(img_names)
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs), all_images

def calculate_metrics(y_true, y_pred, y_probs):
    """Calculate comprehensive evaluation metrics"""
    print("\n📊 Calculating metrics...")
    
    # Overall accuracy
    accuracy = accuracy_score(y_true, y_pred)
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=[0, 1, 2, 3, 4]
    )
    
    # Weighted averages
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted'
    )
    
    # Quadratic Weighted Kappa (important for DR)
    kappa = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    return {
        'accuracy': accuracy,
        'precision_per_class': precision,
        'recall_per_class': recall,
        'f1_per_class': f1,
        'support_per_class': support,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'kappa': kappa,
        'confusion_matrix': cm
    }

def print_results(metrics):
    """Print evaluation results in a nice format"""
    dr_levels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    
    print("\n" + "=" * 70)
    print("  MODEL EVALUATION RESULTS")
    print("=" * 70)
    
    print(f"\n📈 Overall Metrics:")
    print(f"   Accuracy:          {metrics['accuracy']*100:.2f}%")
    print(f"   Weighted F1-Score: {metrics['f1_weighted']:.4f}")
    print(f"   Weighted Precision:{metrics['precision_weighted']:.4f}")
    print(f"   Weighted Recall:   {metrics['recall_weighted']:.4f}")
    print(f"   Quadratic Kappa:   {metrics['kappa']:.4f}")
    
    print(f"\n📊 Per-Class Performance:")
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-" * 70)
    
    for i, level in enumerate(dr_levels):
        print(f"{level:<15} {metrics['precision_per_class'][i]:<12.4f} "
              f"{metrics['recall_per_class'][i]:<12.4f} "
              f"{metrics['f1_per_class'][i]:<12.4f} "
              f"{metrics['support_per_class'][i]:<10.0f}")
    
    print("=" * 70)

def plot_confusion_matrix(cm, save_path='confusion_matrix.png'):
    """Plot and save confusion matrix"""
    print(f"\n📊 Generating confusion matrix plot...")
    
    dr_levels = ["No DR", "Mild", "Moderate", "Severe", "Prolif."]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=dr_levels, yticklabels=dr_levels,
                cbar_kws={'label': 'Number of Samples'})
    plt.title('Confusion Matrix - Diabetic Retinopathy Classification', 
              fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved confusion matrix to: {save_path}")
    plt.close()

def save_predictions(images, y_true, y_pred, y_probs, save_path='test_predictions.csv'):
    """Save detailed predictions to CSV"""
    print(f"\n💾 Saving predictions...")
    
    dr_levels = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    
    results = []
    for i in range(len(images)):
        row = {
            'image': images[i],
            'true_label': y_true[i],
            'true_class': dr_levels[y_true[i]],
            'predicted_label': y_pred[i],
            'predicted_class': dr_levels[y_pred[i]],
            'correct': y_true[i] == y_pred[i],
            'confidence': y_probs[i][y_pred[i]] * 100
        }
        
        # Add probabilities for each class
        for j, level in enumerate(dr_levels):
            row[f'prob_{level}'] = y_probs[i][j] * 100
        
        results.append(row)
    
    df = pd.DataFrame(results)
    df.to_csv(save_path, index=False)
    print(f"✓ Saved predictions to: {save_path}")
    
    # Print some examples
    print("\n🔍 Sample Predictions:")
    print(df.head(10).to_string(index=False))
    
    # Print misclassifications
    misclassified = df[df['correct'] == False]
    if len(misclassified) > 0:
        print(f"\n⚠️  Misclassified samples: {len(misclassified)} out of {len(df)} ({len(misclassified)/len(df)*100:.2f}%)")
        print("\nTop 5 Misclassifications:")
        print(misclassified.head()[['image', 'true_class', 'predicted_class', 'confidence']].to_string(index=False))

def main():
    """Main testing function"""
    print("=" * 70)
    print("  DIABETIC RETINOPATHY MODEL TESTING")
    print("=" * 70)
    
    # === CONFIGURE THESE PATHS ===
    image_dir = 'D:\\Experiments with Deep Learning\\DR Kaggle\\train\\train\\resized_train'
    test_csv = 'test_labels.csv'
    model_path = 'best_dr_model.pth'
    
    # Verify paths
    if not os.path.exists(image_dir):
        print(f"\n❌ Error: Image directory not found: {image_dir}")
        print("Please update the 'image_dir' path in this script")
        return
    
    if not os.path.exists(test_csv):
        print(f"\n❌ Error: Test CSV not found: {test_csv}")
        print("Run 'python split_dataset.py' first to create test_labels.csv")
        return
    
    print(f"\n📂 Image directory: {image_dir}")
    print(f"📊 Test CSV: {test_csv}")
    print(f"🤖 Model: {model_path}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")
    
    # Load model
    model = load_model(model_path)
    if model is None:
        return
    model = model.to(device)
    
    # Prepare test dataset
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    test_dataset = DRDataset(image_dir, test_csv, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)
    
    # Run testing
    y_pred, y_true, y_probs, images = test_model(model, test_loader, device)
    
    # Calculate metrics
    metrics = calculate_metrics(y_true, y_pred, y_probs)
    
    # Print results
    print_results(metrics)
    
    # Generate confusion matrix
    plot_confusion_matrix(metrics['confusion_matrix'], 'confusion_matrix.png')
    
    # Save predictions
    save_predictions(images, y_true, y_pred, y_probs, 'test_predictions.csv')
    
    print("\n" + "=" * 70)
    print("✅ TESTING COMPLETE!")
    print("=" * 70)
    print("\nGenerated files:")
    print("  📊 confusion_matrix.png - Visual confusion matrix")
    print("  📄 test_predictions.csv - Detailed predictions for each image")
    print("\n💡 Tip: Review misclassified samples to improve your model")
    print()

if __name__ == '__main__':
    main()
