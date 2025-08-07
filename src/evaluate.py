import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
from itertools import cycle

def compute_metrics(true_labels, predictions):
    """
    Compute classification metrics.

    Args:
        true_labels (list): True labels.
        predictions (list): Predicted labels.

    Returns:
        dict: Dictionary containing accuracy, precision, recall, and F1-score (weighted, macro, micro).
    """
    accuracy = accuracy_score(true_labels, predictions)
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        true_labels, predictions, average='weighted', zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        true_labels, predictions, average='macro', zero_division=0
    )
    precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
        true_labels, predictions, average='micro', zero_division=0
    )
    
    return {
        'accuracy': accuracy,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_micro': precision_micro,
        'recall_micro': recall_micro,
        'f1_micro': f1_micro
    }

def evaluate_model(model, test_loader, criterion, device, num_classes, class_names):
    """
    Evaluate the model on the test set and generate visualizations.

    Args:
        model (nn.Module): Trained model.
        test_loader (DataLoader): DataLoader for test data.
        criterion: Loss function.
        device: Device to run the model on.
        num_classes (int): Number of classes.
        class_names (list): List of class names.

    Returns:
        tuple: (metrics, test_loss)
    """
    model.eval()
    test_predictions = []
    test_labels = []
    test_probs = []
    test_loss = 0.0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            test_loss += criterion(outputs, labels).item()
            predictions = torch.argmax(outputs, dim=1).cpu().numpy()
            probs = F.softmax(outputs, dim=1).cpu().numpy()
            test_predictions.extend(predictions)
            test_labels.extend(labels.cpu().numpy())
            test_probs.extend(probs)
    
    # Compute metrics
    metrics = compute_metrics(test_labels, test_predictions)
    precision_per_class, recall_per_class, f1_per_class, _ = precision_recall_fscore_support(test_labels, test_predictions, average=None)
    
    # Print metrics
    print("\n=== Test Set Evaluation Metrics ===")
    print(f"Test Loss: {test_loss/len(test_loader):.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
    print(f"Recall (weighted): {metrics['recall_weighted']:.4f}")
    print(f"F1-score (weighted): {metrics['f1_weighted']:.4f}")
    print(f"Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"Recall (macro): {metrics['recall_macro']:.4f}")
    print(f"F1-score (macro): {metrics['f1_macro']:.4f}")
    print(f"Precision (micro): {metrics['precision_micro']:.4f}")
    print(f"Recall (micro): {metrics['recall_micro']:.4f}")
    print(f"F1-score (micro): {metrics['f1_micro']:.4f}")
    
    # Print per-class metrics
    print("\n=== Per-class Metrics ===")
    for i, class_name in enumerate(class_names):
        print(f"Class '{class_name}':")
        print(f"  Precision: {precision_per_class[i]:.4f}")
        print(f"  Recall: {recall_per_class[i]:.4f}")
        print(f"  F1-score: {f1_per_class[i]:.4f}")
    
    # Shorten class names for visualization
    short_class_names = [name[:15] for name in class_names]
    
    # Plot confusion matrix (sample counts)
    cm = confusion_matrix(test_labels, test_predictions)
    plt.figure(figsize=(max(10, num_classes), max(8, num_classes * 0.8)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', xticklabels=short_class_names, yticklabels=short_class_names,
                annot_kws={"size": 12}, cbar_kws={'label': 'Number of Samples'})
    plt.title('Confusion Matrix (Sample Counts)', fontsize=16)
    plt.xlabel('Predicted', fontsize=14)
    plt.ylabel('True', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix_counts.png')
    plt.close()
    
    # Plot confusion matrix (normalized)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)
    plt.figure(figsize=(max(10, num_classes), max(8, num_classes * 0.8)))
    sns.heatmap(cm_normalized * 100, annot=True, fmt='.2f', cmap='YlOrRd', xticklabels=short_class_names, yticklabels=short_class_names,
                annot_kws={"size": 12}, cbar_kws={'label': 'Percentage (%)'})
    plt.title('Confusion Matrix (Normalized %)', fontsize=16)
    plt.xlabel('Predicted', fontsize=14)
    plt.ylabel('True', fontsize=14)
    plt.xticks(rotation=45, ha='right', fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix_normalized.png')
    plt.close()
    
    # Plot ROC curves
    test_labels_bin = label_binarize(test_labels, classes=range(num_classes))
    test_probs = np.array(test_probs)
    plt.figure(figsize=(10, 8))
    colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'green', 'red', 'purple'])
    for i, color in zip(range(num_classes), colors):
        fpr, tpr, _ = roc_curve(test_labels_bin[:, i], test_probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f'ROC curve of class {short_class_names[i]} (AUC = {roc_auc:.2f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate', fontsize=14)
    plt.title('ROC Curves for Multi-class (One-vs-Rest)', fontsize=16)
    plt.legend(loc="lower right", fontsize=10)
    plt.savefig('roc_curves.png')
    plt.close()
    
    return metrics, test_loss / len(test_loader)

def plot_training_history(history):
    """
    Plot training and validation loss, accuracy, and F1-score.

    Args:
        history (dict): Training history with train_loss, val_loss, val_accuracy, and val_f1.
    """
    plt.figure(figsize=(12, 4))
    
    # Plot loss
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Train and Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # Plot accuracy and F1-score
    plt.subplot(1, 2, 2)
    plt.plot(history['val_accuracy'], label='Val Accuracy')
    plt.plot(history['val_f1'], label='Val F1-score')
    plt.title('Val Accuracy and F1-score')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()