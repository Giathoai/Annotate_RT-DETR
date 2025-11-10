import os
import cv2
import torch
import torch.nn as nn
import numpy as np
import argparse
from tqdm import tqdm
from PIL import Image

# Import các thành phần CHÍNH XÁC từ repo
from src.core import YAMLConfig
import torchvision.transforms as T

# ---------------------------------------------------------------------------
# THAY ĐỔI 1: Khôi phục lại đầy đủ 80 lớp COCO.
# Điều này là BẮT BUỘC để hàm vẽ tra cứu đúng tên "person" (ID 0)
# ---------------------------------------------------------------------------
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
    'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
    'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
    'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush'
]

# Tạo màu sắc ngẫu nhiên
np.random.seed(42)
COLORS = np.random.randint(0, 255, size=(len(COCO_CLASSES), 3), dtype="uint8")

def draw_predictions_cv2(frame, boxes, scores, labels, conf_thresh):
    """
    Vẽ các hộp, nhãn và điểm số lên khung hình (dùng CV2).
    """
    for i in range(len(boxes)):
        score = scores[i]
        label_id = labels[i]
        box = boxes[i]
        
        x1, y1, x2, y2 = [int(p) for p in box]
        
        # Hàm này bây giờ sẽ tra cứu COCO_CLASSES[0] và lấy 'person'
        label_name = COCO_CLASSES[label_id] if 0 <= label_id < len(COCO_CLASSES) else "Unknown"
        color = [int(c) for c in COLORS[label_id]]
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{label_name}: {score:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(frame, (x1, y1 - text_height - baseline), (x1 + text_width, y1), color, -1)
        cv2.putText(frame, text, (x1, y1 - baseline // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        
    return frame

def main(args):
    # 1. Thiết lập thiết bị
    device = torch.device(args.device)
    if args.device == 'cuda:0' and not torch.cuda.is_available():
        print("Yêu cầu CUDA nhưng không có sẵn. Chuyển sang CPU.")
        device = torch.device('cpu')

    # 2. Tải Config và Trọng số
    print(f"Tải config từ: {args.config}")
    cfg = YAMLConfig(args.config, resume=args.weights)
    print(f"Tải trọng số từ: {args.weights}")
    checkpoint = torch.load(args.weights, map_location='cpu')
    
    if 'ema' in checkpoint:
        state = checkpoint['ema']['module']
    else:
        state = checkpoint['model']
    
    cfg.model.load_state_dict(state)

    # 3. Xây dựng Mô hình
    print("Xây dựng mô hình ở chế độ deploy...")
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = cfg.model.deploy()
            self.postprocessor = cfg.postprocessor.deploy()
        def forward(self, images, orig_target_sizes):
            outputs = self.model(images)
            outputs = self.postprocessor(outputs, orig_target_sizes)
            return outputs

    model = Model().to(device).eval()

    # 4. Xây dựng Hàm Biến đổi
    transforms = T.Compose([
        T.Resize((640, 640)), 
        T.ToTensor(),
    ])

    # 5. Mở Video đầu vào
    print(f"Mở video đầu vào: {args.source}")
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở tệp video {args.source}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # ---------------------------------------------------------------------------
    # THAY ĐỔI 2: Tạo thư mục 'labels' để chứa các tệp .txt
    # ---------------------------------------------------------------------------
    output_dir = os.path.dirname(args.output)
    label_dir = os.path.join(output_dir, "labels")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True) # Tạo thư mục labels

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(args.output, fourcc, fps, (frame_width, frame_height))
    print(f"Lưu video kết quả vào: {args.output}")
    print(f"Lưu các tệp .txt label vào: {label_dir}") # Thông báo cho người dùng

    # 7. Xử lý từng khung hình
    print("Bắt đầu xử lý video...")
    
    # ---------------------------------------------------------------------------
    # THAY ĐỔI 3: Thêm bộ đếm frame và tên video gốc
    # ---------------------------------------------------------------------------
    video_basename = os.path.splitext(os.path.basename(args.source))[0]
    frame_idx = 0
    
    with tqdm(total=total_frames, desc="Processing video", unit="frame") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            original_frame = frame.copy()
            
            # --- Bước Tiền xử lý (Pre-processing) ---
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            im_pil = Image.fromarray(frame_rgb)
            w, h = im_pil.size
            orig_size = torch.tensor([h, w])[None].to(device)
            im_data = transforms(im_pil)[None].to(device)

            # --- Bước Dự đoán (Inference) ---
            with torch.no_grad():
                outputs = model(im_data, orig_size)
            
            labels_batch, boxes_batch, scores_batch = outputs
            scores = scores_batch[0].cpu().numpy()
            labels = labels_batch[0].cpu().numpy()
            boxes = boxes_batch[0].cpu().numpy()

            # --- Bước Hậu xử lý (Post-processing) ---
            
            # ---------------------------------------------------------------------------
            # THAY ĐỔI 4: Lọc kết quả
            # Chỉ giữ lại 'person' (ID 0) VÀ có độ tự tin > ngưỡng
            # ---------------------------------------------------------------------------
            keep_conf = scores > args.conf_thresh
            keep_class = labels == 0  # 0 là ID cho lớp 'person'
            keep = keep_conf & keep_class # Kết hợp cả hai điều kiện

            filtered_boxes = boxes[keep]
            filtered_scores = scores[keep]
            filtered_labels = labels[keep]

            # Vẽ các hộp đã lọc lên khung hình gốc
            processed_frame = draw_predictions_cv2(
                original_frame, 
                filtered_boxes, 
                filtered_scores, 
                filtered_labels, 
                args.conf_thresh
            )
            
            # Ghi khung hình video
            out.write(processed_frame)
            
            # ---------------------------------------------------------------------------
            # THAY ĐỔI 5: Ghi file .txt (YOLO format)
            # ---------------------------------------------------------------------------
            # Tạo tên tệp .txt, ví dụ: "my_video_frame_000001.txt"
            label_filename = f"{video_basename}_frame_{frame_idx:06d}.txt"
            label_path = os.path.join(label_dir, label_filename)

            with open(label_path, 'w') as f:
                for i in range(len(filtered_boxes)):
                    box = filtered_boxes[i]
                    class_id = filtered_labels[i] # Sẽ luôn là 0
                    
                    # Chuyển đổi [x1, y1, x2, y2] (pixel) sang [class_id, x_center, y_center, width, height] (normalized)
                    x1, y1, x2, y2 = box
                    box_w = x2 - x1
                    box_h = y2 - y1
                    x_center = x1 + (box_w / 2)
                    y_center = y1 + (box_h / 2)
                    
                    # Chuẩn hóa
                    x_center_norm = x_center / frame_width
                    y_center_norm = y_center / frame_height
                    width_norm = box_w / frame_width
                    height_norm = box_h / frame_height
                    
                    # Ghi vào tệp .txt
                    f.write(f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")

            pbar.update(1)
            frame_idx += 1 # Tăng bộ đếm frame

    # 8. Giải phóng tài nguyên
    cap.release()
    out.release()
    print("Hoàn tất xử lý video.")
    print(f"Video kết quả đã được lưu tại: {args.output}")
    print(f"Các tệp label .txt đã được lưu tại: {label_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RT-DETR Video Inference Script (FIXED + YOLO TXT Output)")
    parser.add_argument('-c', '--config', type=str, required=True, help="Đường dẫn đến tệp config .yml")
    parser.add_argument('-r', '--weights', type=str, required=True, help="Đường dẫn đến tệp trọng số .pth (được dùng như 'resume')")
    parser.add_argument('--source', type=str, required=True, help="Đường dẫn đến video đầu vào")
    parser.add_argument('--output', type=str, default="output/video_result.mp4", help="Đường dẫn để lưu video kết quả")
    parser.add_argument('--conf_thresh', type=float, default=0.5, help="Ngưỡng tự tin")
    parser.add_argument('--device', type=str, default='cuda:0', help="Thiết bị chạy ('cuda:0' hoặc 'cpu')")
    
    args = parser.parse_args()
    args.resume = args.weights
    
    main(args)