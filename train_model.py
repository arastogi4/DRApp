"""
Training script for Diabetic Retinopathy Detection using EfficientNet-B0
"""
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import glob
import os
from tqdm import tqdm
import pandas as pd

class DRDataset(Dataset):
    """Dataset for Diabetic Retinopathy images"""
    def __init__(self, image_dir, labels_csv, transform=None):
        """
        Args:
            image_dir: Directory containing .jpeg images
            labels_csv: CSV file with columns 'image' and 'level'
            transform: Optional transform to apply to images
        """
        self.image_dir = image_dir
        self.transform = transform
        
        # Load labels from CSV
        self.labels_df = pd.read_csv(labels_csv)
        print(f"Loaded {len(self.labels_df)} labels from {labels_csv}")
        
        # Create a mapping from image name to label
        self.labels_dict = dict(zip(self.labels_df['image'], self.labels_df['level']))
        
        # Get list of images that have labels
        self.image_names = list(self.labels_dict.keys())
        
        # Verify images exist
        missing_count = 0
        valid_images = []
        for img_name in self.image_names:
            img_path = os.path.join(image_dir, f"{img_name}.jpeg")
            if os.path.exists(img_path):
                valid_images.append(img_name)
            else:
                missing_count += 1
        
        self.image_names = valid_images
        
        if missing_count > 0:
            print(f"⚠ Warning: {missing_count} images from CSV not found in {image_dir}")
        
        print(f"✓ Dataset ready with {len(self.image_names)} images")
    
    def __len__(self):
        return len(self.image_names)
    
    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        img_path = os.path.join(self.image_dir, f"{img_name}.jpeg")
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Get label
        label = self.labels_dict[img_name]
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label

def create_model(num_classes=5, pretrained=True):
    """Create EfficientNet-B0 model for DR classification"""
    model = models.efficientnet_b0(pretrained=pretrained)
    
    # Modify the classifier for 5 DR severity levels
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model

def train_model(image_dir, train_csv, val_csv=None, epochs=10, batch_size=16, learning_rate=0.001):
    """
    Train the DR detection model
    
    Args:
        image_dir: Directory containing the .jpeg images
        train_csv: Path to training labels CSV
        val_csv: Path to validation labels CSV (optional)
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
    """
    
    # Data transforms with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    print("\n📚 Creating datasets...")
    train_dataset = DRDataset(image_dir, train_csv, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    
    val_loader = None
    if val_csv:
        val_dataset = DRDataset(image_dir, val_csv, transform=val_transform)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Setup model, loss, optimizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = create_model(num_classes=5, pretrained=True)
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2)
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * train_correct / train_total:.2f}%'
            })
        
        avg_train_loss = train_loss / len(train_loader)
        train_accuracy = 100 * train_correct / train_total
        
        print(f'Epoch {epoch+1} - Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        
        # Validation phase
        if val_loader:
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} [Val]'):
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            avg_val_loss = val_loss / len(val_loader)
            val_accuracy = 100 * val_correct / val_total
            
            print(f'Epoch {epoch+1} - Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
            
            scheduler.step(avg_val_loss)
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), 'best_dr_model.pth')
                print('✓ Best model saved!')
    
    # Save final model
    torch.save(model.state_dict(), 'final_dr_model.pth')
    print('Training complete! Model saved.')
    
    return model

if __name__ == '__main__':
    """
    Example usage - UPDATE THESE PATHS to match your setup:
    
    1. image_dir: Directory containing all your .jpeg retinal images
    2. train_csv: Path to train_labels.csv (from split_dataset.py)
    3. val_csv: Path to validation_labels.csv (from split_dataset.py)
    """
    
    # === CONFIGURE THESE PATHS ===
    image_dir = 'D:\\Experiments with Deep Learning\\DR Kaggle\\train\\train\\resized_train'
    train_csv = 'train_labels.csv'
    val_csv = 'validation_labels.csv'
    
    # Verify files exist
    import os
    if not os.path.exists(image_dir):
        print(f"❌ Error: Image directory not found: {image_dir}")
        print("Please update the 'image_dir' path in this script")
        exit(1)
    
    if not os.path.exists(train_csv):
        print(f"❌ Error: Training CSV not found: {train_csv}")
        print("Run 'python split_dataset.py' first to create the split CSV files")
        exit(1)
    
    print("=" * 60)
    print("  DIABETIC RETINOPATHY MODEL TRAINING")
    print("=" * 60)
    print(f"\n📂 Image directory: {image_dir}")
    print(f"📊 Training CSV: {train_csv}")
    print(f"📊 Validation CSV: {val_csv}")
    print()
    
    # Train the model
    model = train_model(
        image_dir=image_dir,
        train_csv=train_csv,
        val_csv=val_csv,
        epochs=15,
        batch_size=16,
        learning_rate=0.001
    )
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print("\nModel files saved:")
    print("  - best_dr_model.pth (best validation performance)")
    print("  - final_dr_model.pth (final epoch)")
    print("\nNext steps:")
    print("  1. Run 'python app.py' to start the web server")
    print("  2. Open http://localhost:8000 in your browser")
    print("  3. Upload face/eye images to test predictions!")
    print()