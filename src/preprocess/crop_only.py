import argparse
from pathlib import Path
from tqdm import tqdm
from PIL import Image

import torch
from facenet_pytorch import MTCNN

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMG_EXTS

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def pick_largest_face(boxes):
    areas = []
    for b in boxes:
        x1, y1, x2, y2 = b
        areas.append((x2 - x1) * (y2 - y1))
    idx = max(range(len(areas)), key=lambda i: areas[i])
    return boxes[idx]

def crop_with_padding(img: Image.Image, box, pad_ratio=0.25):
    w, h = img.size
    x1, y1, x2, y2 = box
    bw = x2 - x1
    bh = y2 - y1
    pad_w = bw * pad_ratio
    pad_h = bh * pad_ratio

    nx1 = clamp(int(x1 - pad_w), 0, w - 1)
    ny1 = clamp(int(y1 - pad_h), 0, h - 1)
    nx2 = clamp(int(x2 + pad_w), 1, w)
    ny2 = clamp(int(y2 + pad_h), 1, h)

    return img.crop((nx1, ny1, nx2, ny2))

def iter_images(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and is_image(p):
            yield p

def process_class(mtcnn: MTCNN, in_dir: Path, out_dir: Path,
                  min_face: int, pad_ratio: float, suffix: str):
    ensure_dir(out_dir)

    saved = 0
    skipped_noface = 0
    skipped_small = 0
    skipped_bad = 0

    imgs = list(iter_images(in_dir))
    pbar = tqdm(imgs, desc=f"crop -> {out_dir.name}", unit="img")

    for img_path in pbar:
        try:
            img = Image.open(img_path).convert("RGB")
        except:
            skipped_bad += 1
            continue

        boxes, probs = mtcnn.detect(img)
        if boxes is None or len(boxes) == 0:
            skipped_noface += 1
            continue

        box = pick_largest_face(boxes)
        x1, y1, x2, y2 = box
        if (x2 - x1) < min_face or (y2 - y1) < min_face:
            skipped_small += 1
            continue

        face = crop_with_padding(img, box, pad_ratio=pad_ratio)

        # 保留原文件名（可选加后缀防止覆盖）
        out_name = img_path.stem + suffix + ".jpg"
        out_path = out_dir / out_name
        face.save(out_path, quality=95)

        saved += 1
        pbar.set_postfix(saved=saved, noface=skipped_noface, small=skipped_small)

    return {
        "saved": saved,
        "skipped_noface": skipped_noface,
        "skipped_small": skipped_small,
        "skipped_bad": skipped_bad
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_root", type=str, required=True,
                        help="输入根目录，必须包含 real/ 和 fake/")
    parser.add_argument("--out_root", type=str, required=True,
                        help="输出根目录，将生成 out_root/real 和 out_root/fake")
    parser.add_argument("--min_face", type=int, default=40,
                        help="过滤过小的人脸（像素）")
    parser.add_argument("--pad_ratio", type=float, default=0.25,
                        help="裁剪时边缘扩展比例")
    parser.add_argument("--device", type=str, default="auto",
                        help="auto/cuda/cpu")
    parser.add_argument("--suffix", type=str, default="",
                        help="输出文件名附加后缀，例如 _crop（默认不加）")
    args = parser.parse_args()

    in_root = Path(args.in_root)
    out_root = Path(args.out_root)

    in_real = in_root / "real"
    in_fake = in_root / "fake"
    if not in_real.exists() or not in_fake.exists():
        raise FileNotFoundError(f"输入目录必须包含 real/ 和 fake/：{in_root}")

    out_real = out_root / "real"
    out_fake = out_root / "fake"
    ensure_dir(out_real)
    ensure_dir(out_fake)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    mtcnn = MTCNN(keep_all=True, device=device)

    stats_real = process_class(mtcnn, in_real, out_real, args.min_face, args.pad_ratio, args.suffix)
    stats_fake = process_class(mtcnn, in_fake, out_fake, args.min_face, args.pad_ratio, args.suffix)

    print("\n✅ 裁剪完成")
    print(f"输出目录：{out_root.resolve()}")
    print(f"real: {stats_real}")
    print(f"fake: {stats_fake}")

if __name__ == "__main__":
    main()
