
"""
Split Diabetic Retinopathy Dataset into Train/Validation/Test Sets
Uses stratified sampling to ensure balanced class distribution
"""
import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np

# Load the data
print("📂 Loading trainLabels.csv...")
df = pd.read_csv('/mnt/user-data/uploads/trainLabels.csv')

print(f"✓ Loaded {len(df)} samples\n")

# Check class distribution
print("📊 Original class distribution:")
print(df['level'].value_counts().sort_index())
print(f"\nClass percentages:")
print((df['level'].value_counts(normalize=True).sort_index() * 100).round(2))
print()

# Define ratios
train_ratio = 0.60
val_ratio = 0.20
test_ratio = 0.20

print(f"🎯 Target split: {train_ratio*100:.0f}% train, {val_ratio*100:.0f}% val, {test_ratio*100:.0f}% test\n")

# First split: separate training set from (validation + test)
print("🔀 Performing stratified split...")
df_train, df_remaining = train_test_split(
    df,
    test_size=(1 - train_ratio),
    random_state=42,
    stratify=df['level']  # Stratify by DR severity level
)

# Calculate the validation size relative to the remaining data
relative_val_size = val_ratio / (val_ratio + test_ratio)

# Second split: separate validation and test sets
df_val, df_test = train_test_split(
    df_remaining,
    test_size=(1 - relative_val_size),
    random_state=42,
    stratify=df_remaining['level']  # Stratify again
)

# Print results
print("✓ Split completed!\n")
print("=" * 60)
print("DATASET SPLIT SUMMARY")
print("=" * 60)
print(f"Training set:   {len(df_train):5d} samples ({len(df_train)/len(df)*100:.1f}%)")
print(f"Validation set: {len(df_val):5d} samples ({len(df_val)/len(df)*100:.1f}%)")
print(f"Test set:       {len(df_test):5d} samples ({len(df_test)/len(df)*100:.1f}%)")
print(f"Total:          {len(df):5d} samples")
print("=" * 60)
print()

# Verify class distribution in each set
print("📊 Class distribution verification:")
print("\n--- Training Set ---")
print(df_train['level'].value_counts().sort_index())
print(f"Percentages: {(df_train['level'].value_counts(normalize=True).sort_index() * 100).round(2).to_dict()}")

print("\n--- Validation Set ---")
print(df_val['level'].value_counts().sort_index())
print(f"Percentages: {(df_val['level'].value_counts(normalize=True).sort_index() * 100).round(2).to_dict()}")

print("\n--- Test Set ---")
print(df_test['level'].value_counts().sort_index())
print(f"Percentages: {(df_test['level'].value_counts(normalize=True).sort_index() * 100).round(2).to_dict()}")
print()

# Save to CSV files
print("💾 Saving split datasets...")
df_train.to_csv('/mnt/user-data/outputs/train_labels.csv', index=False)
df_val.to_csv('/mnt/user-data/outputs/validation_labels.csv', index=False)
df_test.to_csv('/mnt/user-data/outputs/test_labels.csv', index=False)

print("✓ Saved to:")
print("  - train_labels.csv")
print("  - validation_labels.csv")
print("  - test_labels.csv")
print()

# Create a summary file
summary = {
    'Dataset': ['Training', 'Validation', 'Test', 'Total'],
    'Samples': [len(df_train), len(df_val), len(df_test), len(df)],
    'Percentage': [
        f"{len(df_train)/len(df)*100:.1f}%",
        f"{len(df_val)/len(df)*100:.1f}%",
        f"{len(df_test)/len(df)*100:.1f}%",
        "100.0%"
    ]
}

# Add class counts
for level in range(5):
    summary[f'Level_{level}'] = [
        df_train[df_train['level'] == level].shape[0],
        df_val[df_val['level'] == level].shape[0],
        df_test[df_test['level'] == level].shape[0],
        df[df['level'] == level].shape[0]
    ]

summary_df = pd.DataFrame(summary)
summary_df.to_csv('/mnt/user-data/outputs/split_summary.csv', index=False)

print("📊 Summary saved to: split_summary.csv")
print()
print(summary_df.to_string(index=False))
print()

print("=" * 60)
print("✅ DATASET SPLIT COMPLETE!")
print("=" * 60)
print("\nYou can now use these CSV files in your training script:")
print("  df_train = pd.read_csv('train_labels.csv')")
print("  df_val = pd.read_csv('validation_labels.csv')")
print("  df_test = pd.read_csv('test_labels.csv')")
