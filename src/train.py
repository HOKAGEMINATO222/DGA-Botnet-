import torch
import os
from tqdm import tqdm

def train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs, model_dir):
    """
    Train a model and save the best model based on validation F1-score.

    Args:
        model (nn.Module): The model to train.
        train_loader (DataLoader): DataLoader for training data.
        val_loader (DataLoader): DataLoader for validation data.
        criterion: Loss function.
        optimizer: Optimizer.
        device: Device to run the model on (cuda or cpu).
        num_epochs (int): Number of epochs to train.
        model_dir (str): Directory to save the model.

    Returns:
        dict: Training history with train_loss, val_loss, val_accuracy, and val_f1.
    """
    best_val_f1 = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_accuracy': [], 'val_f1': []}
    
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Evaluate on validation set
        model.eval()
        val_predictions = []
        val_labels = []
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                val_loss += criterion(outputs, labels).item()
                predictions = torch.argmax(outputs, dim=1).cpu().numpy()
                val_predictions.extend(predictions)
                val_labels.extend(labels.cpu().numpy())
        
        # Compute metrics
        from evaluate import compute_metrics
        metrics = compute_metrics(val_labels, val_predictions)
        history['train_loss'].append(train_loss / len(train_loader))
        history['val_loss'].append(val_loss / len(val_loader))
        history['val_accuracy'].append(metrics['accuracy'])
        history['val_f1'].append(metrics['f1_weighted'])
        
        # Print metrics
        print(f"Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f}, "
              f"Val Loss: {val_loss/len(val_loader):.4f}, "
              f"Accuracy: {metrics['accuracy']:.4f}, "
              f"Precision (weighted): {metrics['precision_weighted']:.4f}, "
              f"Recall (weighted): {metrics['recall_weighted']:.4f}, "
              f"F1 (weighted): {metrics['f1_weighted']:.4f}, "
              f"Precision (macro): {metrics['precision_macro']:.4f}, "
              f"Recall (macro): {metrics['recall_macro']:.4f}, "
              f"F1 (macro): {metrics['f1_macro']:.4f}, "
              f"Precision (micro): {metrics['precision_micro']:.4f}, "
              f"Recall (micro): {metrics['recall_micro']:.4f}, "
              f"F1 (micro): {metrics['f1_micro']:.4f}")
        
        # Save best model
        if metrics['f1_weighted'] > best_val_f1:
            best_val_f1 = metrics['f1_weighted']
            os.makedirs(model_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(model_dir, 'best_model.pth'))
    
    return history