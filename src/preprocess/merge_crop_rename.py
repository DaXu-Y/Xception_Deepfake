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
    # boxes: (n,4) [x1,y1,x2,y2]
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


def process_one_split(
    mtcnn: MTCNN,
    in_root: Path,
    out_dir: Path,
    prefix: str,
    start_index: int,
    digits: int,
    min_face: int,
    pad_ratio: float
):
    """
    将 in_root 下的所有图片裁脸后保存到 out_dir
    命名规则：{prefix}{index:0{digits}d}.jpg
    返回：保存数量、跳过数量、结束index（下一个可用index）
    """
    saved = 0
    skipped_noface = 0
    skipped_small = 0
    skipped_bad = 0

    ensure_dir(out_dir)

    idx = start_index
    imgs = list(iter_images(in_root))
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

        out_name = f"{prefix}{idx:0{digits}d}.jpg"
        out_path = out_dir / out_name
        face.save(out_path, quality=95)

        idx += 1
        saved += 1

        pbar.set_postfix(saved=saved, noface=skipped_noface, small=skipped_small)

    stats = {
        "saved": saved,
        "skipped_noface": skipped_noface,
        "skipped_small": skipped_small,
        "skipped_bad": skipped_bad
    }
    return stats, idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="输入数据集根目录列表，每个根目录下应包含 real/ 和 fake/（可多层子目录）"
    )
    parser.add_argument("--out_root", type=str, required=True,
                        help="输出根目录，最终生成 out_root/real 和 out_root/fake")
    parser.add_argument("--prefix", type=str, default="0000_10_000",
                        help="文件名前缀，例如 0000_10_000")
    parser.add_argument("--digits", type=int, default=6,
                        help="编号位数：6 表示 000001")
    parser.add_argument("--min_face", type=int, default=40,
                        help="最小人脸尺寸过滤（像素）")
    parser.add_argument("--pad_ratio", type=float, default=0.25,
                        help="裁剪时边缘扩展比例，避免裁太紧")
    parser.add_argument("--device", type=str, default="auto",
                        help="auto/cuda/cpu")
    parser.add_argument("--reset_index_each_class", action="store_true",
                        help="若设置，则 real 和 fake 各自从0编号；否则两类共用同一个连续编号（一般不建议）")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_real = out_root / "real"
    out_fake = out_root / "fake"

    ensure_dir(out_real)
    ensure_dir(out_fake)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    mtcnn = MTCNN(keep_all=True, device=device)

    # 编号策略：默认 real 从0，fake 从0（更符合“分别统一到 real/fake 文件夹”的习惯）
    real_idx = 0
    fake_idx = 0
    shared_idx = 0

    all_stats = {}

    for in_path_str in args.inputs:
        ds_root = Path(in_path_str)
        real_dir = ds_root / "real"
        fake_dir = ds_root / "fake"

        if not real_dir.exists() or not fake_dir.exists():
            raise FileNotFoundError(
                f"输入目录 {ds_root} 下必须存在 real/ 和 fake/。当前找到：{real_dir.exists()=}, {fake_dir.exists()=}"
            )

        ds_name = ds_root.name
        all_stats[ds_name] = {}

        if args.reset_index_each_class:
            # 两类共用一个编号序列（不太推荐，容易混淆；但你若真想“全局从0到最后一张”可用）
            stats_r, shared_idx = process_one_split(
                mtcnn, real_dir, out_real, args.prefix, shared_idx, args.digits, args.min_face, args.pad_ratio
            )
            stats_f, shared_idx = process_one_split(
                mtcnn, fake_dir, out_fake, args.prefix, shared_idx, args.digits, args.min_face, args.pad_ratio
            )
        else:
            # 默认：real 单独编号，fake 单独编号（更清晰）
            stats_r, real_idx = process_one_split(
                mtcnn, real_dir, out_real, args.prefix, real_idx, args.digits, args.min_face, args.pad_ratio
            )
            stats_f, fake_idx = process_one_split(
                mtcnn, fake_dir, out_fake, args.prefix, fake_idx, args.digits, args.min_face, args.pad_ratio
            )

        all_stats[ds_name]["real"] = stats_r
        all_stats[ds_name]["fake"] = stats_f

    print("\n✅ 全部处理完成")
    print(f"输出：{out_root.resolve()}")
    print("统计信息：")
    for ds, s in all_stats.items():
        print(f"- {ds}")
        print(f"  real: {s['real']}")
        print(f"  fake: {s['fake']}")

    if args.reset_index_each_class:
        print(f"\n编号方式：real+fake 共用一个序列，最终编号到 {shared_idx-1}")
    else:
        print(f"\n编号方式：real 和 fake 各自独立编号")
        print(f"real 最终编号到 {real_idx-1}，fake 最终编号到 {fake_idx-1}")


if __name__ == "__main__":
    main()
