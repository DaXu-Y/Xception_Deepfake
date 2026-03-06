# infer.py
import os
import argparse
import json
from glob import glob

import torch
from PIL import Image
from torchvision import transforms

from models import XceptionBinary
from dataset import IMAGENET_MEAN, IMAGENET_STD
from utils import load_checkpoint


def build_eval_tf(img_size: int = 299):
    return transforms.Compose([
        transforms.Resize(int(img_size * 1.15)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_threshold(out_dir: str, default_t: float = 0.5):
    report_path = os.path.join(out_dir, "eval_report.json")
    if os.path.exists(report_path):
        with open(report_path, "r", encoding="utf-8") as f:
            r = json.load(f)
        return float(r.get("best_threshold_from_val", default_t))
    return default_t


def gather_images(path: str):
    if os.path.isdir(path):
        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
        files = []
        for e in exts:
            files += glob(os.path.join(path, e))
        return sorted(files)
    return [path]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="outputs/xception_pretrained/best.pt")
    parser.add_argument("--input", type=str, required=True, help="image path or a directory")
    parser.add_argument("--img_size", type=int, default=299)
    parser.add_argument("--out_dir", type=str, default="outputs/xception_pretrained")
    parser.add_argument("--threshold", type=float, default=-1.0, help="if <0, load from eval_report.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = XceptionBinary(pretrained=False).to(device)
    load_checkpoint(args.ckpt, model, map_location=device)
    model.eval()

    tf = build_eval_tf(args.img_size)
    t = args.threshold if args.threshold >= 0 else load_threshold(args.out_dir, 0.5)

    files = gather_images(args.input)
    if len(files) == 0:
        raise FileNotFoundError("No images found.")

    print("threshold =", t)
    for fp in files:
        img = Image.open(fp).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logit = model(x)
            prob = torch.sigmoid(logit).item()

        pred = 1 if prob >= t else 0
        print(f"{fp} -> prob={prob:.4f} pred={pred} (>=t means 1)")

    print("\n注意：pred=1 对应哪个类别取决于 ImageFolder 的 class_to_idx（看 outputs/.../class_map.json）")


if __name__ == "__main__":
    main()
