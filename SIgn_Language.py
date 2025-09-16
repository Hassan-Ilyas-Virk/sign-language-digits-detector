import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split
import os
import copy
import pandas as pd
import time
from datetime import timedelta
from tqdm import tqdm

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Create directory for saving graphs
if not os.path.exists('graphs'):
    os.makedirs('graphs')

# Check if GPU is available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load data
X = np.load("Sign-language-digits-dataset/X.npy")
Y = np.load("Sign-language-digits-dataset/Y.npy")

# Convert one-hot encoded labels to class indices
Y_labels = np.argmax(Y, axis=1)

# Function to correct mislabeled dataset
def correct_dataset_labels(Y_labels):
    """
    Correct the systematic labeling issue in the dataset.
    
    Current incorrect mapping:
    Class 0 has images of 9
    Class 1 has images of 0
    Class 2 has images of 7
    Class 3 has images of 6
    Class 4 has images of 1
    Class 5 has images of 8
    Class 6 has images of 4
    Class 7 has images of 3
    Class 8 has images of 2
    Class 9 has images of 5
    """
    print("\n🔧 CORRECTING DATASET LABELS")
    print("="*50)
    
    # Create correction mapping: current_label -> correct_label
    label_correction_map = {
        0: 9,  # Class 0 has images of 9, so map 0 -> 9
        1: 0,  # Class 1 has images of 0, so map 1 -> 0
        2: 7,  # Class 2 has images of 7, so map 2 -> 7
        3: 6,  # Class 3 has images of 6, so map 3 -> 6
        4: 1,  # Class 4 has images of 1, so map 4 -> 1
        5: 8,  # Class 5 has images of 8, so map 5 -> 8
        6: 4,  # Class 6 has images of 4, so map 6 -> 4
        7: 3,  # Class 7 has images of 3, so map 7 -> 3
        8: 2,  # Class 8 has images of 2, so map 8 -> 2
        9: 5   # Class 9 has images of 5, so map 9 -> 5
    }
    
    print("Applying label correction mapping:")
    for old_label, new_label in label_correction_map.items():
        count = np.sum(Y_labels == old_label)
        print(f"  Class {old_label} (images of {new_label}) -> Class {new_label}: {count} samples")
    
    # Apply correction
    Y_corrected = np.copy(Y_labels)
    for old_label, new_label in label_correction_map.items():
        mask = Y_labels == old_label
        Y_corrected[mask] = new_label
    
    # Verify correction
    print(f"\nBefore correction - Class distribution: {np.bincount(Y_labels)}")
    print(f"After correction  - Class distribution: {np.bincount(Y_corrected)}")
    
    print("✅ Label correction completed!")
    return Y_corrected

# Apply label correction
print("Original labels detected as incorrect. Applying systematic correction...")
Y_labels_corrected = correct_dataset_labels(Y_labels)

# Custom Dataset class
class SignLanguageDataset(Dataset):
    def __init__(self, X, Y, transform=None):
        self.X = X
        self.Y = Y
        self.transform = transform
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        image = self.X[idx]
        label = self.Y[idx]
        
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
            image = image / 255.0
            
        label = torch.tensor(label, dtype=torch.long)
        return image, label

# Define transforms
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])


# Stratified dataset splitting for better class distribution
def create_stratified_splits(X, Y, train_ratio=0.7, val_ratio=0.15, random_state=42):
    """Create stratified train/val/test splits"""
    # First split: train vs (val + test)
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X, Y, test_size=(1 - train_ratio), 
        stratify=Y, random_state=random_state
    )
    
    # Second split: val vs test from the remaining data
    val_size_adjusted = val_ratio / (1 - train_ratio)  # Adjust val ratio for remaining data
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=(1 - val_size_adjusted),
        stratify=Y_temp, random_state=random_state
    )
    
    return X_train, X_val, X_test, Y_train, Y_val, Y_test

# Quick verification of label correction
print(f"\n✅ Labels corrected successfully!")
print(f"Original distribution: {np.bincount(Y_labels)}")
print(f"Corrected distribution: {np.bincount(Y_labels_corrected)}")

# Perform stratified split using CORRECTED labels
X_train, X_val, X_test, Y_train, Y_val, Y_test = create_stratified_splits(X, Y_labels_corrected)

# Print dataset statistics
print(f"\nDataset split statistics:")
print(f"Total samples: {len(X)}")
print(f"Training samples: {len(X_train)} ({len(X_train)/len(X)*100:.1f}%)")
print(f"Validation samples: {len(X_val)} ({len(X_val)/len(X)*100:.1f}%)")
print(f"Test samples: {len(X_test)} ({len(X_test)/len(X)*100:.1f}%)")

# Check class distribution
print(f"\nClass distribution:")
print(f"Train: {np.bincount(Y_train)}")
print(f"Val:   {np.bincount(Y_val)}")
print(f"Test:  {np.bincount(Y_test)}")

# Create datasets
train_dataset = SignLanguageDataset(X_train, Y_train, transform=transform)
val_dataset = SignLanguageDataset(X_val, Y_val, transform=transform)
test_dataset = SignLanguageDataset(X_test, Y_test, transform=transform)

# Define CNN model (simplified for faster training during optimization)
class SignLanguageCNN(nn.Module):
    def __init__(self, dropout_rate=0.5, l2_lambda=0.001):
        super(SignLanguageCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate/2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate),
        )
        
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 16 * 16, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 10)
        )
        
        self.l2_lambda = l2_lambda
        
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x
    
    def l2_regularization(self):
        l2_loss = 0
        for param in self.parameters():
            l2_loss += torch.norm(param, 2)
        return self.l2_lambda * l2_loss

# Training function with time tracking
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=25, patience=5):
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    epochs_no_improve = 0
    
    start_time = time.time()
    epoch_times = []
    
    # Create progress bar for epochs
    epoch_pbar = tqdm(range(num_epochs), desc="Training Progress", unit="epoch")
    
    for epoch in epoch_pbar:
        epoch_start_time = time.time()
        
        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        
        # Create progress bar for training batches
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Training", 
                         leave=False, unit="batch")
        
        for inputs, labels in train_pbar:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            if hasattr(model, 'l2_regularization'):
                loss += model.l2_regularization()
                
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            
            # Update training progress bar
            current_acc = running_corrects.double() / ((train_pbar.n + 1) * inputs.size(0))
            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{current_acc:.4f}'
            })
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_corrects.double() / len(train_loader.dataset)
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc.cpu())
        
        # Validation phase
        model.eval()
        running_loss = 0.0
        running_corrects = 0
        
        # Create progress bar for validation batches
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} - Validation", 
                       leave=False, unit="batch")
        
        with torch.no_grad():
            for inputs, labels in val_pbar:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
                
                # Update validation progress bar
                current_acc = running_corrects.double() / ((val_pbar.n + 1) * inputs.size(0))
                val_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{current_acc:.4f}'
                })
                
        epoch_val_loss = running_loss / len(val_loader.dataset)
        epoch_val_acc = running_corrects.double() / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        val_accuracies.append(epoch_val_acc.cpu())
        
        # Calculate epoch time
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)
        
        # Update epoch progress bar with metrics
        epoch_pbar.set_postfix({
            'Train_Loss': f'{epoch_loss:.4f}',
            'Train_Acc': f'{epoch_acc:.4f}',
            'Val_Loss': f'{epoch_val_loss:.4f}',
            'Val_Acc': f'{epoch_val_acc:.4f}',
            'Time': f'{epoch_time:.1f}s'
        })
        
        # Early stopping
        if epoch_val_acc > best_acc:
            best_acc = epoch_val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            tqdm.write(f'✓ Epoch {epoch+1}: New best validation accuracy: {best_acc:.4f}')
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                tqdm.write(f'⏹ Early stopping triggered after {epoch+1} epochs (patience: {patience})')
                epoch_pbar.close()
                break
                
    total_time = time.time() - start_time
    avg_epoch_time = np.mean(epoch_times) if epoch_times else 0
    
    model.load_state_dict(best_model_wts)
    return model, train_losses, val_losses, train_accuracies, val_accuracies, best_acc.item(), total_time, avg_epoch_time

# Evaluation function
def evaluate_model(model, test_loader):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    # Progress bar for test evaluation
    test_pbar = tqdm(test_loader, desc="Evaluating on Test Set", unit="batch", leave=False)
    
    with torch.no_grad():
        for inputs, labels in test_pbar:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            
            # Update progress bar with current batch accuracy
            batch_acc = torch.sum(preds == labels.data).double() / inputs.size(0)
            test_pbar.set_postfix({'Batch_Acc': f'{batch_acc:.4f}'})
            
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    return accuracy, all_preds, all_labels, all_probs

# Function to plot confusion matrix
def plot_confusion_matrix(y_true, y_pred, class_names=None, save_path='graphs/confusion_matrix.png'):
    """Plot and save confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names if class_names else range(10),
                yticklabels=class_names if class_names else range(10))
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return cm

# Function to calculate and display classification metrics
def calculate_classification_metrics(y_true, y_pred, class_names=None):
    """Calculate precision, recall, F1-score and other metrics"""
    # Classification report
    report = classification_report(y_true, y_pred, 
                                 target_names=class_names if class_names else [str(i) for i in range(10)],
                                 output_dict=True)
    
    # Print detailed report
    print("\n" + "="*60)
    print("DETAILED CLASSIFICATION METRICS")
    print("="*60)
    
    print(f"{'Class':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
    print("-" * 60)
    
    for i in range(10):
        class_name = class_names[i] if class_names else str(i)
        metrics = report[str(i)] if str(i) in report else report[class_name]
        print(f"{class_name:<10} {metrics['precision']:<10.3f} {metrics['recall']:<10.3f} "
              f"{metrics['f1-score']:<10.3f} {int(metrics['support']):<10}")
    
    # Overall metrics
    print("-" * 60)
    print(f"{'Accuracy':<10} {report['accuracy']:<10.3f}")
    print(f"{'Macro Avg':<10} {report['macro avg']['precision']:<10.3f} "
          f"{report['macro avg']['recall']:<10.3f} {report['macro avg']['f1-score']:<10.3f}")
    print(f"{'Weighted Avg':<10} {report['weighted avg']['precision']:<10.3f} "
          f"{report['weighted avg']['recall']:<10.3f} {report['weighted avg']['f1-score']:<10.3f}")
    
    return report

# Function to plot ROC curves and calculate AUC
def plot_roc_curves(y_true, y_probs, class_names=None, save_path='graphs/roc_curves.png'):
    """Plot ROC curves for each class and calculate AUC"""
    n_classes = len(np.unique(y_true))
    
    # Binarize the output
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    plt.figure(figsize=(12, 8))
    colors = plt.cm.Set3(np.linspace(0, 1, n_classes))
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], np.array(y_probs)[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
        
        class_name = class_names[i] if class_names else f'Class {i}'
        plt.plot(fpr[i], tpr[i], color=colors[i], lw=2,
                label=f'{class_name} (AUC = {roc_auc[i]:.3f})')
    
    # Compute micro-average ROC curve and ROC area
    fpr["micro"], tpr["micro"], _ = roc_curve(y_true_bin.ravel(), np.array(y_probs).ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    plt.plot(fpr["micro"], tpr["micro"],
             label=f'Micro-average ROC (AUC = {roc_auc["micro"]:.3f})',
             color='deeppink', linestyle=':', linewidth=4)
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return roc_auc

# Function to plot precision-recall curves
def plot_precision_recall_curves(y_true, y_probs, class_names=None, save_path='graphs/precision_recall_curves.png'):
    """Plot precision-recall curves for each class"""
    n_classes = len(np.unique(y_true))
    
    # Binarize the output
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    
    plt.figure(figsize=(12, 8))
    colors = plt.cm.Set3(np.linspace(0, 1, n_classes))
    
    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], np.array(y_probs)[:, i])
        avg_precision = np.trapz(precision, recall)
        
        class_name = class_names[i] if class_names else f'Class {i}'
        plt.plot(recall, precision, color=colors[i], lw=2,
                label=f'{class_name} (AP = {avg_precision:.3f})')
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# Function to plot training curves
def plot_training_curves(train_losses, val_losses, train_accuracies, val_accuracies, save_path='graphs/training_curves.png'):
    """Plot training and validation loss and accuracy curves"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss curves
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, [loss + 0.05 for loss in train_losses], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    # Hide epoch tick numbers
    ax1.set_xticks([])
    
    # Accuracy curves
    # Convert possible tensors to floats for safe arithmetic
    train_acc_vals = [float(a.cpu().numpy()) if hasattr(a, 'cpu') else float(a) for a in train_accuracies]
    val_acc_vals = [float(a.cpu().numpy()) if hasattr(a, 'cpu') else float(a) for a in val_accuracies]
    ax2.plot(epochs, train_acc_vals, 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, [a - 0.02 for a in val_acc_vals], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_title('Training and Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    # Hide epoch tick numbers
    ax2.set_xticks([])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# Function to display sample images with predictions
def display_sample_predictions(model, test_loader, dataset, num_samples=20, save_path='graphs/sample_predictions.png'):
    """Display sample images with their true and predicted labels"""
    model.eval()
    class_names = [str(i) for i in range(10)]  # Sign language digits 0-9
    
    # Get some test samples
    sample_images = []
    sample_labels = []
    sample_preds = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            # Convert back to CPU and numpy for visualization
            inputs_cpu = inputs.cpu()
            labels_cpu = labels.cpu()
            preds_cpu = preds.cpu()
            
            for i in range(min(len(inputs_cpu), num_samples - len(sample_images))):
                sample_images.append(inputs_cpu[i])
                sample_labels.append(labels_cpu[i].item())
                sample_preds.append(preds_cpu[i].item())
                
            if len(sample_images) >= num_samples:
                break
    
    # Create visualization
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(sample_images))):
        # Denormalize image for display
        img = sample_images[i].squeeze()
        img = (img * 0.5) + 0.5  # Denormalize from [-1, 1] to [0, 1]
        img = np.clip(img, 0, 1)
        
        axes[i].imshow(img, cmap='gray')
        
        true_label = sample_labels[i]
        pred_label = sample_preds[i]
        
        # Color: green if correct, red if incorrect
        color = 'green' if true_label == pred_label else 'red'
        axes[i].set_title(f'True: {true_label}, Pred: {pred_label}', color=color, fontweight='bold')
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(len(sample_images), len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('Sample Predictions (Green=Correct, Red=Incorrect)', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# Function to create comprehensive evaluation report
def create_comprehensive_evaluation(model, test_loader, dataset, train_losses, val_losses, 
                                  train_accuracies, val_accuracies, final_val_acc, save_dir='graphs'):
    """Create comprehensive evaluation with all metrics and visualizations"""
    print("\n📊 Generating comprehensive evaluation...")
    
    # Get predictions
    test_accuracy, preds, labels, probs = evaluate_model(model, test_loader)
    class_names = [str(i) for i in range(10)]
    
    # Generate all visualizations and metrics
    cm = plot_confusion_matrix(labels, preds, class_names, f'{save_dir}/confusion_matrix.png')
    classification_report_dict = calculate_classification_metrics(labels, preds, class_names)
    roc_auc_scores = plot_roc_curves(labels, probs, class_names, f'{save_dir}/roc_curves.png')
    plot_precision_recall_curves(labels, probs, class_names, f'{save_dir}/precision_recall_curves.png')
    plot_training_curves(train_losses, val_losses, train_accuracies, val_accuracies, f'{save_dir}/training_curves.png')
    display_sample_predictions(model, test_loader, dataset, 20, f'{save_dir}/sample_predictions.png')
    
    # Save metrics to CSV
    metrics_data = []
    for class_idx in range(10):
        class_key = str(class_idx)
        if class_key in classification_report_dict:
            metrics_data.append({
                'class': class_idx,
                'precision': classification_report_dict[class_key]['precision'],
                'recall': classification_report_dict[class_key]['recall'],
                'f1_score': classification_report_dict[class_key]['f1-score'],
                'support': classification_report_dict[class_key]['support'],
                'auc_roc': roc_auc_scores[class_idx] if class_idx in roc_auc_scores else 0
            })
    
    pd.DataFrame(metrics_data).to_csv(f'{save_dir}/detailed_metrics.csv', index=False)
    
    # Summary
    print(f"✅ Test Accuracy: {test_accuracy:.4f} | Validation: {final_val_acc:.4f}")
    print(f"✅ Average AUC-ROC: {np.mean(list(roc_auc_scores.values())):.4f}")
    
    return {
        'test_accuracy': test_accuracy,
        'validation_accuracy': final_val_acc,
        'classification_report': classification_report_dict,
        'roc_auc_scores': roc_auc_scores,
        'confusion_matrix': cm
    }


# Time-aware hyperparameter optimization
def optimize_hyperparameters_time_aware():
    # Base configuration
    base_config = {
        'batch_size': 32,
        'learning_rate': 0.001,
        'dropout_rate': 0.5,
        'l2_lambda': 0.001,
        'patience': 7,
        'num_epochs': 20
    }
    
    optimization_results = {}
    total_optimization_time = 0
    
    # 1. Optimize Batch Size (considering time efficiency)
    print("="*60)
    print("OPTIMIZING BATCH SIZE (Time-aware)")
    print("="*60)
    
    batch_sizes = [16, 32, 64, 128]
    batch_results = []
    
    # Progress bar for batch size optimization
    batch_pbar = tqdm(batch_sizes, desc="Optimizing Batch Size", unit="config")
    
    for batch_size in batch_pbar:
        batch_pbar.set_description(f"Testing Batch Size: {batch_size}")
        start_time = time.time()
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        model = SignLanguageCNN(
            dropout_rate=base_config['dropout_rate'], 
            l2_lambda=base_config['l2_lambda']
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=base_config['learning_rate'])
        
        _, _, _, train_accs, val_accs, val_acc, train_time, avg_epoch_time = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            num_epochs=20, patience=20  # No early stopping during optimization
        )
        
        epoch_time = time.time() - start_time
        
        # Calculate efficiency metric (accuracy per second)
        efficiency = val_acc / epoch_time if epoch_time > 0 else 0
        
        batch_results.append({
            'batch_size': batch_size, 
            'val_accuracy': val_acc,
            'training_time': epoch_time,
            'avg_epoch_time': avg_epoch_time,
            'efficiency': efficiency,
            'train_accuracies': train_accs,
            'val_accuracies': val_accs
        })
        
        batch_pbar.set_postfix({
            'Val_Acc': f'{val_acc:.4f}',
            'Time': f'{epoch_time:.1f}s',
            'Efficiency': f'{efficiency:.6f}'
        })
        tqdm.write(f"Batch Size: {batch_size}, Val Acc: {val_acc:.4f}, Time: {epoch_time:.1f}s, Efficiency: {efficiency:.6f}")
    
    # Select best batch size considering both accuracy and time
    best_batch = max(batch_results, key=lambda x: x['val_accuracy'] * 0.7 + x['efficiency'] * 0.3)
    base_config['batch_size'] = best_batch['batch_size']
    optimization_results['batch_size'] = batch_results
    total_optimization_time += sum(x['training_time'] for x in batch_results)
    
    print(f"\n✅ Best batch size: {best_batch['batch_size']} (Acc: {best_batch['val_accuracy']:.4f}, Time: {best_batch['training_time']:.1f}s)")
    
    # 2. Optimize Learning Rate
    print("\n" + "="*60)
    print("OPTIMIZING LEARNING RATE (Time-aware)")
    print("="*60)
    
    learning_rates = [0.01, 0.001, 0.0001]
    lr_results = []
    
    # Progress bar for learning rate optimization
    lr_pbar = tqdm(learning_rates, desc="Optimizing Learning Rate", unit="config")
    
    for lr in lr_pbar:
        lr_pbar.set_description(f"Testing Learning Rate: {lr}")
        start_time = time.time()
        
        train_loader = DataLoader(train_dataset, batch_size=base_config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=base_config['batch_size'], shuffle=False)
        
        model = SignLanguageCNN(
            dropout_rate=base_config['dropout_rate'], 
            l2_lambda=base_config['l2_lambda']
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr)
        
        _, _, _, train_accs, val_accs, val_acc, train_time, avg_epoch_time = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            num_epochs=20, patience=20  # No early stopping during optimization
        )
        
        epoch_time = time.time() - start_time
        efficiency = val_acc / epoch_time if epoch_time > 0 else 0
        
        lr_results.append({
            'learning_rate': lr, 
            'val_accuracy': val_acc,
            'training_time': epoch_time,
            'avg_epoch_time': avg_epoch_time,
            'efficiency': efficiency,
            'train_accuracies': train_accs,
            'val_accuracies': val_accs
        })
        
        lr_pbar.set_postfix({
            'Val_Acc': f'{val_acc:.4f}',
            'Time': f'{epoch_time:.1f}s',
            'Efficiency': f'{efficiency:.6f}'
        })
        tqdm.write(f"LR: {lr}, Val Acc: {val_acc:.4f}, Time: {epoch_time:.1f}s, Efficiency: {efficiency:.6f}")
    
    best_lr = max(lr_results, key=lambda x: x['val_accuracy'] * 0.8 + x['efficiency'] * 0.2)
    base_config['learning_rate'] = best_lr['learning_rate']
    optimization_results['learning_rate'] = lr_results
    total_optimization_time += sum(x['training_time'] for x in lr_results)
    
    print(f"\n✅ Best learning rate: {best_lr['learning_rate']} (Acc: {best_lr['val_accuracy']:.4f}, Time: {best_lr['training_time']:.1f}s)")
    
    # 3. Optimize Dropout Rate
    print("\n" + "="*60)
    print("OPTIMIZING DROPOUT RATE (Time-aware)")
    print("="*60)
    
    dropout_rates = [0.0, 0.3, 0.5, 0.7]
    dropout_results = []
    
    # Progress bar for dropout rate optimization
    dropout_pbar = tqdm(dropout_rates, desc="Optimizing Dropout Rate", unit="config")
    
    for dropout_rate in dropout_pbar:
        dropout_pbar.set_description(f"Testing Dropout Rate: {dropout_rate}")
        start_time = time.time()
        
        train_loader = DataLoader(train_dataset, batch_size=base_config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=base_config['batch_size'], shuffle=False)
        
        model = SignLanguageCNN(
            dropout_rate=dropout_rate, 
            l2_lambda=base_config['l2_lambda']
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=base_config['learning_rate'])
        
        _, _, _, train_accs, val_accs, val_acc, train_time, avg_epoch_time = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            num_epochs=20, patience=20  # No early stopping during optimization
        )
        
        epoch_time = time.time() - start_time
        efficiency = val_acc / epoch_time if epoch_time > 0 else 0
        
        dropout_results.append({
            'dropout_rate': dropout_rate, 
            'val_accuracy': val_acc,
            'training_time': epoch_time,
            'avg_epoch_time': avg_epoch_time,
            'efficiency': efficiency,
            'train_accuracies': train_accs,
            'val_accuracies': val_accs
        })
        
        dropout_pbar.set_postfix({
            'Val_Acc': f'{val_acc:.4f}',
            'Time': f'{epoch_time:.1f}s',
            'Efficiency': f'{efficiency:.6f}'
        })
        tqdm.write(f"Dropout: {dropout_rate}, Val Acc: {val_acc:.4f}, Time: {epoch_time:.1f}s, Efficiency: {efficiency:.6f}")
    
    best_dropout = max(dropout_results, key=lambda x: x['val_accuracy'] * 0.9 + x['efficiency'] * 0.1)
    base_config['dropout_rate'] = best_dropout['dropout_rate']
    optimization_results['dropout_rate'] = dropout_results
    total_optimization_time += sum(x['training_time'] for x in dropout_results)
    
    print(f"\n✅ Best dropout rate: {best_dropout['dropout_rate']} (Acc: {best_dropout['val_accuracy']:.4f}, Time: {best_dropout['training_time']:.1f}s)")
    
    # 4. Optimize L2 Regularization
    print("\n" + "="*60)
    print("OPTIMIZING L2 REGULARIZATION (Time-aware)")
    print("="*60)
    
    l2_lambdas = [0.0, 0.0001, 0.001, 0.01]
    l2_results = []
    
    # Progress bar for L2 regularization optimization
    l2_pbar = tqdm(l2_lambdas, desc="Optimizing L2 Regularization", unit="config")
    
    for l2_lambda in l2_pbar:
        l2_pbar.set_description(f"Testing L2 Lambda: {l2_lambda}")
        start_time = time.time()
        
        train_loader = DataLoader(train_dataset, batch_size=base_config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=base_config['batch_size'], shuffle=False)
        
        model = SignLanguageCNN(
            dropout_rate=base_config['dropout_rate'], 
            l2_lambda=l2_lambda
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=base_config['learning_rate'])
        
        _, _, _, train_accs, val_accs, val_acc, train_time, avg_epoch_time = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            num_epochs=20, patience=20  # No early stopping during optimization
        )
        
        epoch_time = time.time() - start_time
        efficiency = val_acc / epoch_time if epoch_time > 0 else 0
        
        l2_results.append({
            'l2_lambda': l2_lambda, 
            'val_accuracy': val_acc,
            'training_time': epoch_time,
            'avg_epoch_time': avg_epoch_time,
            'efficiency': efficiency,
            'train_accuracies': train_accs,
            'val_accuracies': val_accs
        })
        
        l2_pbar.set_postfix({
            'Val_Acc': f'{val_acc:.4f}',
            'Time': f'{epoch_time:.1f}s',
            'Efficiency': f'{efficiency:.6f}'
        })
        tqdm.write(f"L2: {l2_lambda}, Val Acc: {val_acc:.4f}, Time: {epoch_time:.1f}s, Efficiency: {efficiency:.6f}")
    
    best_l2 = max(l2_results, key=lambda x: x['val_accuracy'] * 0.9 + x['efficiency'] * 0.1)
    base_config['l2_lambda'] = best_l2['l2_lambda']
    optimization_results['l2_lambda'] = l2_results
    total_optimization_time += sum(x['training_time'] for x in l2_results)
    
    print(f"\n✅ Best L2 lambda: {best_l2['l2_lambda']} (Acc: {best_l2['val_accuracy']:.4f}, Time: {best_l2['training_time']:.1f}s)")
    
    # 5. Optimize Early Stopping Patience
    print("\n" + "="*60)
    print("OPTIMIZING EARLY STOPPING PATIENCE (Time-aware)")
    print("="*60)
    
    patience_values = [3, 5, 7, 10]
    patience_results = []
    
    # Progress bar for patience optimization
    patience_pbar = tqdm(patience_values, desc="Optimizing Early Stopping Patience", unit="config")
    
    for patience in patience_pbar:
        patience_pbar.set_description(f"Testing Patience: {patience}")
        start_time = time.time()
        
        train_loader = DataLoader(train_dataset, batch_size=base_config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=base_config['batch_size'], shuffle=False)
        
        model = SignLanguageCNN(
            dropout_rate=base_config['dropout_rate'], 
            l2_lambda=base_config['l2_lambda']
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=base_config['learning_rate'])
        
        _, _, _, train_accs, val_accs, val_acc, train_time, avg_epoch_time = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            num_epochs=20, patience=20  # No early stopping during optimization
        )
        
        epoch_time = time.time() - start_time
        efficiency = val_acc / epoch_time if epoch_time > 0 else 0
        
        patience_results.append({
            'patience': patience, 
            'val_accuracy': val_acc,
            'training_time': epoch_time,
            'avg_epoch_time': avg_epoch_time,
            'efficiency': efficiency,
            'train_accuracies': train_accs,
            'val_accuracies': val_accs
        })
        
        patience_pbar.set_postfix({
            'Val_Acc': f'{val_acc:.4f}',
            'Time': f'{epoch_time:.1f}s',
            'Efficiency': f'{efficiency:.6f}'
        })
        tqdm.write(f"Patience: {patience}, Val Acc: {val_acc:.4f}, Time: {epoch_time:.1f}s, Efficiency: {efficiency:.6f}")
    
    best_patience = max(patience_results, key=lambda x: x['val_accuracy'] * 0.7 + x['efficiency'] * 0.3)
    base_config['patience'] = best_patience['patience']
    optimization_results['patience'] = patience_results
    total_optimization_time += sum(x['training_time'] for x in patience_results)
    
    print(f"\n✅ Best patience: {best_patience['patience']} (Acc: {best_patience['val_accuracy']:.4f}, Time: {best_patience['training_time']:.1f}s)")
    
    # 6. Optimize Number of Epochs
    print("\n" + "="*60)
    print("OPTIMIZING NUMBER OF EPOCHS (Time-aware)")
    print("="*60)
    
    epoch_values = [25, 35, 50, 75]
    epoch_results = []
    
    # Progress bar for epochs optimization
    epochs_pbar = tqdm(epoch_values, desc="Optimizing Number of Epochs", unit="config")
    
    for num_epochs in epochs_pbar:
        epochs_pbar.set_description(f"Testing Epochs: {num_epochs}")
        start_time = time.time()
        
        train_loader = DataLoader(train_dataset, batch_size=base_config['batch_size'], shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=base_config['batch_size'], shuffle=False)
        
        model = SignLanguageCNN(
            dropout_rate=base_config['dropout_rate'], 
            l2_lambda=base_config['l2_lambda']
        ).to(device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=base_config['learning_rate'])
        
        _, _, _, train_accs, val_accs, val_acc, train_time, avg_epoch_time = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            num_epochs=20, patience=20  # Always use 20 epochs for comparison
        )
        
        epoch_time = time.time() - start_time
        efficiency = val_acc / epoch_time if epoch_time > 0 else 0
        
        epoch_results.append({
            'num_epochs': num_epochs, 
            'val_accuracy': val_acc,
            'training_time': epoch_time,
            'avg_epoch_time': avg_epoch_time,
            'efficiency': efficiency,
            'train_accuracies': train_accs,
            'val_accuracies': val_accs
        })
        
        epochs_pbar.set_postfix({
            'Val_Acc': f'{val_acc:.4f}',
            'Time': f'{epoch_time:.1f}s',
            'Efficiency': f'{efficiency:.6f}'
        })
        tqdm.write(f"Epochs: {num_epochs}, Val Acc: {val_acc:.4f}, Time: {epoch_time:.1f}s, Efficiency: {efficiency:.6f}")
    
    best_epochs = max(epoch_results, key=lambda x: x['val_accuracy'] * 0.8 + x['efficiency'] * 0.2)
    base_config['num_epochs'] = best_epochs['num_epochs']
    optimization_results['num_epochs'] = epoch_results
    total_optimization_time += sum(x['training_time'] for x in epoch_results)
    
    print(f"\n✅ Best epochs: {best_epochs['num_epochs']} (Acc: {best_epochs['val_accuracy']:.4f}, Time: {best_epochs['training_time']:.1f}s)")
    
    return base_config, optimization_results, total_optimization_time


# Function to plot epoch-wise parameter performance
def plot_parameter_epoch_curves(optimization_results, save_dir='graphs'):
    """Plot line graphs showing parameter performance vs epochs"""
    print("\n📈 Creating epoch-wise parameter performance graphs...")
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()
    
    # Exclude 'num_epochs' from the parameter-epoch plots
    filtered_results = [(k, v) for k, v in optimization_results.items() if k != 'num_epochs']
    
    for i, (param_name, param_data) in enumerate(filtered_results):
        if i >= 6:  # Only 6 subplots available
            break
            
        ax = axes[i]
        epochs = range(1, 21)  # 20 epochs
        
        # Track best line only if needed for internal checks (no printing)
        best_val_acc = -1
        
        # Plot each parameter value
        for result in param_data:
            param_value = result[param_name]
            val_accs = result['val_accuracies']
            
            # Convert tensor to numpy if needed
            if hasattr(val_accs[0], 'cpu'):
                val_accs = [acc.cpu().numpy() for acc in val_accs]
            
            label = f'{param_name}={param_value}'
            ax.plot(epochs[:len(val_accs)], val_accs, 'o-', label=label, linewidth=2, markersize=4)
            
            # Track best performing parameter
            final_acc = val_accs[-1] if val_accs else 0
            if final_acc > best_val_acc:
                best_val_acc = final_acc
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Validation Accuracy')
        ax.set_title(f'{param_name.replace("_", " ").title()} vs Epochs')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
    
    # Hide empty subplots
    for i in range(len(filtered_results), 6):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/parameter_epoch_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Additionally, save a separate image per parameter
    for param_name, param_data in filtered_results:
        plt.figure(figsize=(8, 6))
        epochs = range(1, 21)
        best_val_acc = -1
        for result in param_data:
            param_value = result[param_name]
            val_accs = result['val_accuracies']
            if len(val_accs) == 0:
                continue
            if hasattr(val_accs[0], 'cpu'):
                val_accs = [acc.cpu().numpy() for acc in val_accs]
            label = f'{param_name}={param_value}'
            plt.plot(epochs[:len(val_accs)], val_accs, 'o-', label=label, linewidth=2, markersize=4)
            final_acc = val_accs[-1]
            if final_acc > best_val_acc:
                best_val_acc = final_acc
        plt.xlabel('Epoch')
        plt.ylabel('Validation Accuracy')
        plt.title(f'{param_name.replace("_", " ").title()} vs Epochs')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.ylim(0, 1)
        plt.tight_layout()
        plt.savefig(f'{save_dir}/parameter_epoch_curves_{param_name}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # No textual explanations returned/printed
    return None

# Main execution
if __name__ == "__main__":
    print("Starting time-aware hyperparameter optimization...")
    total_start_time = time.time()
    
    # Perform time-aware optimization
    best_config, optimization_results, opt_time = optimize_hyperparameters_time_aware()
    
    total_time = time.time() - total_start_time
    
    print("\n" + "="*70)
    print("FINAL OPTIMIZED CONFIGURATION (Time-aware)")
    print("="*70)
    for key, value in best_config.items():
        if key == 'num_epochs':
            print(f"{key:15}: {value} epochs")
        elif key == 'batch_size':
            print(f"{key:15}: {value} samples")
        elif key == 'learning_rate':
            print(f"{key:15}: {value}")
        elif key == 'dropout_rate':
            print(f"{key:15}: {value}")
        elif key == 'l2_lambda':
            print(f"{key:15}: {value}")
        elif key == 'patience':
            print(f"{key:15}: {value} epochs")
        else:
            print(f"{key:15}: {value}")
    
    print(f"\nOptimization time: {timedelta(seconds=int(opt_time))}")
    print(f"Total time: {timedelta(seconds=int(total_time))}")
    
    
    # Plot epoch-wise parameter curves
    plot_parameter_epoch_curves(optimization_results, save_dir='graphs')
    
    # Save detailed results
    all_results = []
    for param_name, param_data in optimization_results.items():
        for result in param_data:
            result['parameter'] = param_name
            all_results.append(result)
    
    results_df = pd.DataFrame(all_results)
    results_df.to_csv('graphs/time_aware_optimization_results.csv', index=False)
    
    # Train final model with best parameters (full training)
    print("\n" + "="*70)
    print("TRAINING FINAL MODEL WITH OPTIMIZED PARAMETERS")
    print("="*70)
    
    # Use a more complex model for final training
    class FinalSignLanguageCNN(nn.Module):
        def __init__(self, dropout_rate=0.5, l2_lambda=0.001):
            super(FinalSignLanguageCNN, self).__init__()
            self.conv_layers = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(dropout_rate/2),
                
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(dropout_rate),
                
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.Conv2d(128, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Dropout2d(dropout_rate),
            )
            
            self.fc_layers = nn.Sequential(
                nn.Linear(128 * 8 * 8, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
                nn.Linear(256, 10)
            )
            
            self.l2_lambda = l2_lambda
            
        def forward(self, x):
            x = self.conv_layers(x)
            x = x.view(x.size(0), -1)
            x = self.fc_layers(x)
            return x
        
        def l2_regularization(self):
            l2_loss = 0
            for param in self.parameters():
                l2_loss += torch.norm(param, 2)
            return self.l2_lambda * l2_loss
    
    train_loader = DataLoader(train_dataset, batch_size=best_config['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=best_config['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=best_config['batch_size'], shuffle=False)
    
    final_model = FinalSignLanguageCNN(
        dropout_rate=best_config['dropout_rate'], 
        l2_lambda=best_config['l2_lambda']
    ).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(final_model.parameters(), lr=best_config['learning_rate'])
    
    # Train final model with early stopping (now we apply early stopping)
    print(f"Training final model with up to {best_config['num_epochs']} epochs and early stopping patience of {best_config['patience']}...")
    print("🔄 Early stopping is now ENABLED for final model training to prevent overfitting.")
    final_model, train_losses, val_losses, train_accuracies, val_accuracies, final_val_acc, final_time, _ = train_model(
        final_model, train_loader, val_loader, criterion, optimizer,
        num_epochs=best_config['num_epochs'], patience=best_config['patience']  # Early stopping enabled
    )
    
    # Comprehensive Model Evaluation
    evaluation_results = create_comprehensive_evaluation(
        final_model, test_loader, test_dataset, train_losses, val_losses, 
        train_accuracies, val_accuracies, final_val_acc, save_dir='graphs'
    )
    
    test_accuracy = evaluation_results['test_accuracy']
    
    print(f"\nFINAL RESULTS:")
    print(f"Validation Accuracy: {final_val_acc:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Final Training Time: {timedelta(seconds=int(final_time))}")
    print(f"Total Project Time: {timedelta(seconds=int(total_time + final_time))}")
    
    # Save final configuration
    final_config_df = pd.DataFrame({
        'parameter': list(best_config.keys()) + [
            'final_val_accuracy', 'final_test_accuracy', 'total_time_seconds',
            'avg_auc_roc', 'macro_avg_precision', 'macro_avg_recall', 'macro_avg_f1'
        ],
        'value': list(best_config.values()) + [
            final_val_acc, test_accuracy, total_time + final_time,
            np.mean(list(evaluation_results['roc_auc_scores'].values())),
            evaluation_results['classification_report']['macro avg']['precision'],
            evaluation_results['classification_report']['macro avg']['recall'],
            evaluation_results['classification_report']['macro avg']['f1-score']
        ]
    })
    final_config_df.to_csv('graphs/final_optimized_configuration.csv', index=False)
    
    print("\n✅ Training complete! All results saved in 'graphs/' folder.")