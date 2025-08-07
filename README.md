# Fake Domain Classification

## Giới thiệu

Dự án này sử dụng Machine Learning để phân loại tên miền giả mạo.

Các thử nghiệm được chạy trên kaggle và dược lưu tại notebooks:
model_comparison: thử nghiệm chọn mô hình ngôn ngữ lớn
freeze_model : thử nghiệm chọn đóng băng bao nhiêu tầng
dl_model: các mô hình deeplearning
roberta-fine-tune: mô hình được tinh chỉnh cuối cùng
adverasial-attack: triển khai tấn công đối kháng vào mô hình

## Hướng dẫn chạy

1. Cài đặt môi trường:
   ```bash
   conda activate fake_domain_classification
   pip install -r requirements.txt
   ```
