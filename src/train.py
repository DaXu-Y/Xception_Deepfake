# train.py
import os
import argparse
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay

from dataset import build_loaders
from models import DeepfakeBinary, freeze_backbone, unfreeze_backbone
from utils import set_seed, compute_metrics, save_checkpoint, load_checkpoint, save_json


def run_one_epoch(
    model: nn.Module,
    loader,
    optimizer,
    scaler,
    device: torch.device,
    train: bool = True,
    clip_grad: float = 1.0
) -> Tuple[float, np.ndarray, np.ndarray]:

    if train:
        model.train()
    else:
        model.eval()

    loss_fn = nn.BCEWithLogitsLoss()
    total_loss = 0.0

    all_y = []
    all_prob = []

    pbar = tqdm(loader, desc="train" if train else "val", ncols=100)

    for images, labels in pbar:

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float().view(-1, 1)

        with torch.set_grad_enabled(train):

            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):

                logits = model(images)
                loss = loss_fn(logits, labels)

            if train:

                optimizer.zero_grad(set_to_none=True)

                scaler.scale(loss).backward()

                if clip_grad is not None and clip_grad > 0:

                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

                scaler.step(optimizer)
                scaler.update()

        total_loss += float(loss.item()) * images.size(0)

        prob = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)
        y = labels.detach().cpu().numpy().reshape(-1).astype(np.int64)

        all_prob.append(prob)
        all_y.append(y)

        pbar.set_postfix(loss=float(loss.item()))

    avg_loss = total_loss / len(loader.dataset)

    y_true = np.concatenate(all_y, axis=0)
    y_prob = np.concatenate(all_prob, axis=0)

    return avg_loss, y_true, y_prob


def save_roc_curve(y_true, y_prob, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def save_confusion_matrix(y_true, y_prob, save_path, threshold=0.5, class_names=("real", "fake")):
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, values_format="d")
    ax.set_title(f"Confusion Matrix (threshold={threshold:.2f})")

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--data_root", type=str, default="dataset")
    parser.add_argument("--img_size", type=int, default=299)
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--freeze_epochs", type=int, default=2)
    parser.add_argument("--drop_rate", type=float, default=0.2)

    parser.add_argument("--model", type=str, default="xception",
                        choices=["xception", "resnet50", "densenet121"],
                        help="choose model")

    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--resume", type=str, default="")

    args = parser.parse_args()

    set_seed(args.seed)

    out_dir = os.path.join(args.out_dir, args.model)
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.backends.cudnn.benchmark = True

    train_loader, val_loader, test_loader, class_to_idx = build_loaders(
        args.data_root,
        args.img_size,
        args.batch_size,
        args.num_workers
    )

    save_json({"class_to_idx": class_to_idx},
              os.path.join(out_dir, "class_map.json"))

    print("class_to_idx:", class_to_idx)

    model = DeepfakeBinary(
        model_name=args.model,
        pretrained=True,
        drop_rate=args.drop_rate
    ).to(device)

    print("[model] =", args.model)
    print("[model backbone] =", model.backbone.__class__.__name__)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    start_epoch = 0
    best_val_auc = -1.0

    if args.resume:

        start_epoch, best_val_auc = load_checkpoint(
            args.resume,
            model,
            optimizer,
            scheduler,
            scaler,
            map_location=device
        )

        start_epoch += 1

        print(f"[resume] start_epoch={start_epoch}, best_val_auc={best_val_auc:.4f}")

    writer = SummaryWriter(log_dir=os.path.join(out_dir, "tb"))

    if args.freeze_epochs > 0 and start_epoch == 0:

        freeze_backbone(model)

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr,
            weight_decay=args.weight_decay
        )

    for epoch in range(start_epoch, args.epochs):

        if epoch == args.freeze_epochs:

            unfreeze_backbone(model)

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=min(args.lr, 1e-4),
                weight_decay=args.weight_decay
            )

            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.epochs - epoch
            )

        train_loss, tr_y, tr_prob = run_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            train=True
        )

        val_loss, va_y, va_prob = run_one_epoch(
            model,
            val_loader,
            optimizer=None,
            scaler=scaler,
            device=device,
            train=False
        )

        train_metrics = compute_metrics(tr_y, tr_prob, threshold=0.5)
        val_metrics = compute_metrics(va_y, va_prob, threshold=0.5)

        lr_now = optimizer.param_groups[0]["lr"]

        scheduler.step()

        print(f"\nEpoch [{epoch+1}/{args.epochs}] lr={lr_now:.6f}")
        print(f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        print(f"val_auc={val_metrics['roc_auc']:.4f} val_f1={val_metrics['f1']:.4f} val_acc={val_metrics['acc']:.4f}")

        writer.add_scalar("loss/train", train_loss, epoch)
        writer.add_scalar("loss/val", val_loss, epoch)
        writer.add_scalar("lr", lr_now, epoch)

        for k, v in train_metrics.items():
            if isinstance(v, (int, float)) and k != "confusion_matrix":
                writer.add_scalar(f"metrics_train/{k}", v, epoch)

        for k, v in val_metrics.items():
            if isinstance(v, (int, float)) and k != "confusion_matrix":
                writer.add_scalar(f"metrics_val/{k}", v, epoch)

        save_checkpoint(
            os.path.join(out_dir, "last.pt"),
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_val_auc
        )

        cur_auc = val_metrics["roc_auc"]

        if np.isfinite(cur_auc) and cur_auc > best_val_auc:

            best_val_auc = float(cur_auc)

            save_checkpoint(
                os.path.join(out_dir, "best.pt"),
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                best_val_auc
            )

            roc_path = os.path.join(out_dir, "roc_curve.png")
            cm_path = os.path.join(out_dir, "confusion_matrix.png")

            # 这里最好按你的 class_map.json 确认 0/1 的语义
            class_names = ("real", "fake")

            fig_roc = save_roc_curve(va_y, va_prob, roc_path)
            writer.add_figure("best/roc_curve", fig_roc, global_step=epoch)
            plt.close(fig_roc)

            fig_cm = save_confusion_matrix(
                va_y,
                va_prob,
                cm_path,
                threshold=0.5,
                class_names=class_names
            )
            writer.add_figure("best/confusion_matrix", fig_cm, global_step=epoch)
            plt.close(fig_cm)

            writer.flush()

            print(f"[best] val_auc improved to {best_val_auc:.4f}")
            print(f"[best] saved ROC to: {roc_path}")
            print(f"[best] saved confusion matrix to: {cm_path}")

    writer.close()

    print("Training done.")
    print("Best checkpoint:", os.path.join(out_dir, "best.pt"))


if __name__ == "__main__":
    main()