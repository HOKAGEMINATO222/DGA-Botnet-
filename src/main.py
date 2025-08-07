import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import torch.optim as optim
from data.dataset import load_and_preprocess_data, CDataset
from models.cnn import CharCNN
from src.train import train_model
from src.evaluate import evaluate_model, plot_training_history

def main():
    # Tham số
    data_path = "data/data_1.csv" 
    max_length = 80
    num_epochs = 10
    embedding_dim = 64
    num_filters = 100
    kernel_sizes = [3, 4, 5]
    drop_prob = 0.2
    learning_rate = 0.001
    model_dir = "models/cnn"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Tải và tiền xử lý dữ liệu
    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader, num_labels, class_names = load_and_preprocess_data(
        data_path, max_length=max_length
    )

    # Khởi tạo mô hình
    vocab_size = len(train_dataset.vocabulary) + 2  # +2 cho <unk> và <pad>
    model = CharCNN(
        vocab_size=vocab_size,
        output_size=num_labels,
        embedding_dim=embedding_dim,
        num_filters=num_filters,
        kernel_sizes=kernel_sizes,
        drop_prob=drop_prob
    ).to(device)

    # Định nghĩa hàm mất mát và bộ tối ưu
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Huấn luyện mô hình
    history = train_model(model, train_loader, val_loader, criterion, optimizer, device, num_epochs, model_dir)

    # Đánh giá mô hình
    test_metrics, test_loss = evaluate_model(model, test_loader, criterion, device, num_labels, class_names)

    # Vẽ lịch sử huấn luyện
    plot_training_history(history)

if __name__ == "__main__":
    main()