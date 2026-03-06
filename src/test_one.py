import os
import json
import argparse
import torch
import torchvision.transforms as T
from PIL import Image

from models import XceptionBinary


# =========================
# 1) transform（与训练保持一致）
# =========================
def build_transform(img_size):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# =========================
# 2) 读取 class_map.json
# =========================
def load_class_map(class_map_path):
    with open(class_map_path, "r", encoding="utf-8") as f:
        return json.load(f)["class_to_idx"]


# =========================
# 3) 加载模型
# =========================
def load_model(ckpt_path, device):
    model = XceptionBinary(pretrained=False, drop_rate=0.0).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)

    if "model" in ckpt:
        state = ckpt["model"]
    elif "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    else:
        state = ckpt

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# =========================
# 4) 单图预测
# =========================
@torch.no_grad()
def predict_one(model, img_path, transform, device, class_to_idx):

    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
        logit = model(x)
        p1 = torch.sigmoid(logit).item()  # P(label=1)

    # 根据训练时标签自动转换为 P(fake)
    one_is_fake = (class_to_idx["fake"] == 1)

    if one_is_fake:
        p_fake = p1
    else:
        p_fake = 1 - p1

    return p_fake


# =========================
# 5) main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--img", required=True, help="图片路径")
    parser.add_argument("--ckpt", required=True, help="best.pt路径")
    parser.add_argument("--class_map", default="outputs/xception_pretrained/class_map.json")
    parser.add_argument("--img_size", type=int, default=299)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    class_to_idx = load_class_map(args.class_map)
    transform = build_transform(args.img_size)
    model = load_model(args.ckpt, device)

    p_fake = predict_one(model, args.img, transform, device, class_to_idx)

    pred_name = "FAKE" if p_fake > args.threshold else "REAL"

    print("\n===== Result =====")
    print("Image      :", args.img)
    print("Prediction :", pred_name)
    print(f"P(fake)    : {p_fake:.6f}")
    print(f"P(real)    : {1 - p_fake:.6f}")


if __name__ == "__main__":
    main()
