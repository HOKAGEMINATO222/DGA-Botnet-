import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

class CDataset(Dataset):
    """
    A PyTorch Dataset class for text classification tasks.

    Args:
        texts (list): List of input texts.
        labels (list): List of target labels.
        max_length (int): Maximum length of input texts.
        vocabulary (list, optional): List of characters considered in the dataset. If None, a default vocabulary is used.

    Attributes:
        vocabulary (list): List of characters considered in the dataset.
        identity_mat (np.ndarray): Identity matrix for character encoding.
        texts (list): List of input texts.
        labels (list): List of target labels.
        max_length (int): Maximum length of input texts.
        length (int): Number of samples in the dataset.
    """
    def __init__(self, texts, labels, max_length=80, vocabulary=None):
        self.vocabulary = vocabulary or list("""abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789,;.!?:'\"/\\|_@#$%^&*~`+-=<>()[]{}""")
        self.identity_mat = np.identity(len(self.vocabulary))
        self.texts = texts
        self.labels = labels
        self.max_length = max_length
        self.length = len(self.labels)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        raw_text = self.texts[index]
        data = np.array([self.vocabulary.index(i) + 2 if i in self.vocabulary else 1 for i in list(raw_text)],
                        dtype=np.int32)
        if len(data) > self.max_length:
            data = data[:self.max_length]
        elif 0 < len(data) < self.max_length:
            data = np.concatenate(
                (data, np.zeros((self.max_length - len(data)), dtype=np.int32)))
        elif len(data) == 0:
            data = np.zeros((self.max_length), dtype=np.int32)
        label = self.labels[index]
        return data, label

def load_and_preprocess_data(file_path, max_length=80, test_size=0.3, val_size=0.5, random_state=42):
    """
    Load and preprocess the dataset for DGA classification.

    Args:
        file_path (str): Path to the CSV file containing the dataset.
        max_length (int): Maximum length of input texts.
        test_size (float): Proportion of dataset to use for test+validation split.
        val_size (float): Proportion of test+validation data to use for validation.
        random_state (int): Random seed for reproducibility.

    Returns:
        tuple: (train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader, num_labels, class_names)
    """
    # Load data
    data = pd.read_csv(file_path)
    data = data.dropna(subset=["Domain"]).copy()
    data["Domain"] = data["Domain"].astype(str)

    # Create label mapping
    class_names = data["Malware Family"].unique()
    label_mapping = {family: idx for idx, family in enumerate(class_names)}
    num_labels = len(class_names)

    # Extract texts and labels
    texts = data["Domain"].tolist()
    labels = data["Malware Family"].map(label_mapping).tolist()

    # Split train/(val+test)
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state, stratify=labels
    )

    # Split val/test
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=val_size, random_state=random_state, stratify=temp_labels
    )

    # Create datasets
    train_dataset = CDataset(train_texts, train_labels, max_length)
    val_dataset = CDataset(val_texts, val_labels, max_length)
    test_dataset = CDataset(test_texts, test_labels, max_length)

    # Create dataloaders
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    return train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader, num_labels, class_names