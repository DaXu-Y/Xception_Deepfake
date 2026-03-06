# app_gradio.py
import os
import json
import torch
import gradio as gr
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


class Predictor:
    def __init__(self, ckpt: str, out_dir: str, img_size: int = 299):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = XceptionBinary(pretrained=False).to(self.device)
        load_checkpoint(ckpt, self.model, map_location=self.device)
        self.model.eval()
        self.tf = build_eval_tf(img_size)

        # 读 class_to_idx
        class_map_path = os.path.join(out_dir, "class_map.json")
        self.class_to_idx = None
        if os.path.exists(class_map_path):
            with open(class_map_path, "r", encoding="utf-8") as f:
                self.class_to_idx = json.load(f).get("class_to_idx", None)

        # 读阈值
        self.threshold = 0.5
        report_path = os.path.join(out_dir, "eval_report.json")
        if os.path.exists(report_path):
            with open(report_path, "r", encoding="utf-8") as f:
                self.threshold = float(json.load(f).get("best_threshold_from_val", 0.5))

    def predict(self, img: Image.Image):
        img = img.convert("RGB")
        x = self.tf(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logit = self.model(x)
            prob = torch.sigmoid(logit).item()

        pred = 1 if prob >= self.threshold else 0

        # 尝试把 pred 映射回 class 名称（如果 class_to_idx 存在）
        label = f"pred={pred}"
        if isinstance(self.class_to_idx, dict):
            idx_to_class = {v: k for k, v in self.class_to_idx.items()}
            label = idx_to_class.get(pred, label)

        return {
            "prob(>=t means class 1)": prob,
            "threshold": self.threshold,
            "label": label,
            "class_to_idx": self.class_to_idx
        }


def main():
    ckpt = "outputs/xception_pretrained/best.pt"
    out_dir = "outputs/xception_pretrained"
    pred = Predictor(ckpt, out_dir, img_size=299)

    demo = gr.Interface(
        fn=pred.predict,
        inputs=gr.Image(type="pil"),
        outputs=gr.JSON(),
        title="Deepfake 图像检测（Xception 预训练）",
        description="上传一张图片，返回 fake/real 概率与预测。注意标签映射以 class_map.json 为准。"
    )
    demo.launch()


if __name__ == "__main__":
    main()
