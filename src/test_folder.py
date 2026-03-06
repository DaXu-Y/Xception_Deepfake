import os
import json
import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay

from models import XceptionBinary


# =========================
# 1) transform（要与训练一致）
# =========================
def build_transform(img_size: int):
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


# =========================
# 2) 从class_map.json读取训练时的标签映射
# =========================
def load_class_map(class_map_path: str):
    with open(class_map_path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    class_to_idx = obj["class_to_idx"]
    # 期望包含 fake/real
    assert "fake" in class_to_idx and "real" in class_to_idx, \
        f"class_map.json必须包含fake/real，当前={class_to_idx}"
    return class_to_idx


# =========================
# 3) 加载模型
# =========================
def load_model(ckpt_path: str, device: torch.device):
    model = XceptionBinary(pretrained=False, drop_rate=0.0).to(device)

    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict):
        if "model" in ckpt:
            state = ckpt["model"]
        elif "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif "model_state_dict" in ckpt:
            state = ckpt["model_state_dict"]
        else:
            state = ckpt
    else:
        state = ckpt

    model.load_state_dict(state, strict=True)
    model.eval()
    return model


# =========================
# 4) 收集 test/real 与 test/fake 的图片
#    这里我们统一输出 y_true：
#    real=0, fake=1（推荐）
# =========================
def collect_images(data_root: str):
    real_dir = Path(data_root) / "test" / "real"
    fake_dir = Path(data_root) / "test" / "fake"

    if not real_dir.exists():
        raise FileNotFoundError(f"未找到目录: {real_dir}")
    if not fake_dir.exists():
        raise FileNotFoundError(f"未找到目录: {fake_dir}")

    paths, labels = [], []

    # real => 0
    for p in sorted(real_dir.rglob("*.*")):
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            paths.append(p)
            labels.append(0)

    # fake => 1
    for p in sorted(fake_dir.rglob("*.*")):
        if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            paths.append(p)
            labels.append(1)

    return paths, np.array(labels, dtype=np.int64)


# =========================
# 5) 推理：输出 P(fake)
#    关键：sigmoid(logit) 表示 P(label=1)
#    label=1 到底是 fake 还是 real 由 class_map 决定
# =========================
@torch.no_grad()
def predict_all_prob_fake(model, paths, transform, device, class_to_idx):
    probs_fake = []

    # 训练时：label=1 对应哪个类？
    # sigmoid(logit) = P(label=1)
    one_is_fake = (class_to_idx["fake"] == 1)

    for p in tqdm(paths, desc="Predict", ncols=100):
        img = Image.open(p).convert("RGB")
        x = transform(img).unsqueeze(0).to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
            logit = model(x)  # shape (1,1) or (1,)
            p1 = torch.sigmoid(logit).item()  # P(label=1)

        # 转成 P(fake)
        if one_is_fake:
            p_fake = p1
        else:
            p_fake = 1.0 - p1

        probs_fake.append(p_fake)

    return np.array(probs_fake, dtype=np.float32)


# =========================
# 6) 计算指标（y_true: fake=1 real=0, y_prob: P(fake)）
# =========================
def compute_metrics(y_true, y_prob, thr=0.5):
    y_pred = (y_prob > thr).astype(np.int64)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    cm = confusion_matrix(y_true, y_pred)
    acc = float((y_pred == y_true).mean())

    tp = cm[1, 1]
    fp = cm[0, 1]
    fn = cm[1, 0]

    precision = float(tp / (tp + fp + 1e-9))
    recall = float(tp / (tp + fn + 1e-9))
    f1 = float(2 * precision * recall / (precision + recall + 1e-9))

    return {
        "auc": float(roc_auc),
        "acc": acc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "cm": cm,
        "fpr": fpr,
        "tpr": tpr,
    }


# =========================
# 7) main
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="dataset", help="包含 test/real, test/fake 的根目录")
    parser.add_argument("--ckpt", type=str, required=True, help="best.pt 路径")
    parser.add_argument("--class_map", type=str, default="", help="class_map.json 路径（默认从out_dir里找）")
    parser.add_argument("--img_size", type=int, default=299)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out_dir", type=str, default="outputs/xception_pretrained")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True

    # class_map.json 路径
    class_map_path = args.class_map
    if not class_map_path:
        class_map_path = os.path.join(args.out_dir, "class_map.json")
    class_to_idx = load_class_map(class_map_path)
    print("class_to_idx(from class_map):", class_to_idx)
    print("Note: this script reports y_true(fake=1, real=0) and y_prob=P(fake).")

    transform = build_transform(args.img_size)
    model = load_model(args.ckpt, device)

    paths, y_true = collect_images(args.data_root)
    print("Test samples:", len(paths))

    y_prob_fake = predict_all_prob_fake(model, paths, transform, device, class_to_idx)
    metrics = compute_metrics(y_true, y_prob_fake, thr=args.threshold)

    print("\n===== Test Results (positive class = FAKE) =====")
    print("AUC :", metrics["auc"])
    print("ACC :", metrics["acc"])
    print("F1  :", metrics["f1"])
    print("Precision :", metrics["precision"])
    print("Recall    :", metrics["recall"])
    print("\nConfusion Matrix (rows=true, cols=pred; 0=real,1=fake):\n", metrics["cm"])

    # 保存 CSV
    csv_path = os.path.join(args.out_dir, "predictions.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("path,prob_fake,label_fake,pred_fake,label_name,pred_name\n")

        for p, prob, lab in zip(paths, y_prob_fake, y_true):
            pred = 1 if prob > args.threshold else 0

            label_name = "FAKE" if lab == 1 else "REAL"
            pred_name = "FAKE" if pred == 1 else "REAL"

            f.write(f"{p},{prob:.6f},{lab},{pred},{label_name},{pred_name}\n")

    # 保存 JSON
    json_path = os.path.join(args.out_dir, "test_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "auc": metrics["auc"],
            "acc": metrics["acc"],
            "f1": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "cm": metrics["cm"].tolist(),
            "threshold": args.threshold,
            "label_definition": "y_true: real=0, fake=1; y_prob: P(fake)"
        }, f, ensure_ascii=False, indent=2)

    # ROC 曲线
    plt.figure()
    plt.plot(metrics["fpr"], metrics["tpr"], label=f"AUC={metrics['auc']:.4f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "roc_curve.png"), dpi=300)

    # 混淆矩阵
    disp = ConfusionMatrixDisplay(metrics["cm"])
    disp.plot(values_format="d")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "confusion_matrix.png"), dpi=300)

    print("\nSaved to:", args.out_dir)
    print(" -", csv_path)
    print(" -", json_path)
    print(" -", os.path.join(args.out_dir, "roc_curve.png"))
    print(" -", os.path.join(args.out_dir, "confusion_matrix.png"))


if __name__ == "__main__":
    main()
