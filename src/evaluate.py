# evaluate.py
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import build_loaders
from models import XceptionBinary
from utils import load_checkpoint, compute_metrics, find_best_threshold, save_json


@torch.no_grad()
def collect_probs(model, loader, device):
    model.eval()
    all_y, all_prob = [], []
    for images, labels in tqdm(loader, desc="eval", ncols=100):
        images = images.to(device, non_blocking=True)
        labels = labels.numpy().astype(np.int64)
        logits = model(images)
        prob = torch.sigmoid(logits).cpu().numpy().reshape(-1)
        all_y.append(labels)
        all_prob.append(prob)
    return np.concatenate(all_y), np.concatenate(all_prob)


def plot_cm(cm, out_path, title="Confusion Matrix (labels: 0/1)"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    plt.xticks([0, 1], ["pred=0", "pred=1"])
    plt.yticks([0, 1], ["true=0", "true=1"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i][j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="dataset")
    parser.add_argument("--img_size", type=int, default=299)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--ckpt", type=str, default="outputs/xception_pretrained/best.pt")
    parser.add_argument("--out_dir", type=str, default="outputs/xception_pretrained")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, class_to_idx = build_loaders(
        args.data_root, args.img_size, args.batch_size, args.num_workers
    )
    print("class_to_idx:", class_to_idx, "（记得确认 1 到底对应 real 还是 fake）")

    model = XceptionBinary(pretrained=False).to(device)
    load_checkpoint(args.ckpt, model, map_location=device)

    # 1) val 上找最佳阈值（最大 F1）
    va_y, va_prob = collect_probs(model, val_loader, device)
    best_t, val_best = find_best_threshold(va_y, va_prob)

    # 2) test 固定该阈值评估
    te_y, te_prob = collect_probs(model, test_loader, device)
    test_metrics = compute_metrics(te_y, te_prob, threshold=best_t)

    report = {
        "ckpt": args.ckpt,
        "class_to_idx": class_to_idx,
        "best_threshold_from_val": best_t,
        "val_metrics_at_best_threshold": val_best,
        "test_metrics_at_best_threshold": test_metrics,
    }

    save_json(report, os.path.join(args.out_dir, "eval_report.json"))
    print("\nSaved:", os.path.join(args.out_dir, "eval_report.json"))
    print("best_threshold:", best_t)
    print("test:", {k: v for k, v in test_metrics.items() if k != "confusion_matrix"})

    cm = test_metrics["confusion_matrix"]
    plot_cm(cm, os.path.join(args.out_dir, "confusion_matrix.png"))


if __name__ == "__main__":
    main()
