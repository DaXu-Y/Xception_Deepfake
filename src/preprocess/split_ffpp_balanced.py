import argparse
import random
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def list_images(folder: Path):
    return [p for p in folder.rglob("*") if is_image(p)]


def safe_copy(src: Path, dst: Path, mode: str):
    """
    mode:
      - copy: 复制文件（稳）
      - hardlink: 硬链接（快、省空间；同一磁盘分区才行）
    """
    ensure_dir(dst.parent)
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        if dst.exists():
            dst.unlink()
        dst.hardlink_to(src)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def split_items(items, train_ratio, val_ratio, seed):
    rng = random.Random(seed)
    rng.shuffle(items)
    n = len(items)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = items[:n_train]
    val = items[n_train:n_train + n_val]
    test = items[n_train + n_val:]
    return train, val, test


def export(items, out_dir: Path, mode: str):
    ensure_dir(out_dir)
    for p in items:
        # 你的文件名已是统一命名过的，一般不会冲突；若冲突，后写会覆盖
        safe_copy(p, out_dir / p.name, mode)


def build_output_tree(dst_root: Path):
    for split in ["train", "val", "test"]:
        for cls in ["real", "fake"]:
            ensure_dir(dst_root / "dataset" / split / cls)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src_root", type=str, required=True,
                        help="输入根目录，必须包含 real/ 和 fake/")
    parser.add_argument("--dst_root", type=str, required=True,
                        help="输出根目录，会生成 dst_root/dataset/train|val|test/real|fake")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", type=str, default="copy", choices=["copy", "hardlink"])
    parser.add_argument("--fake_multiplier", type=float, default=1.0,
                        help="fake 相对 real 的倍数：1.0=1:1；2.0=1:2（不建议毕设用太偏）")
    parser.add_argument("--clear_dst", action="store_true",
                        help="清空输出 dst_root 下的 dataset 目录（谨慎）")
    args = parser.parse_args()

    src_root = Path(args.src_root)
    dst_root = Path(args.dst_root)

    src_real = src_root / "real"
    src_fake = src_root / "fake"

    if not src_real.exists() or not src_fake.exists():
        raise FileNotFoundError(f"src_root 必须包含 real/ 和 fake/：{src_root}")

    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio 必须 < 1.0")

    # 清空输出 dataset（可选）
    dataset_root = dst_root / "dataset"
    if args.clear_dst and dataset_root.exists():
        shutil.rmtree(dataset_root)

    build_output_tree(dst_root)

    # 读取图片
    real_imgs = list_images(src_real)
    fake_imgs = list_images(src_fake)

    if len(real_imgs) == 0 or len(fake_imgs) == 0:
        raise RuntimeError(f"real 或 fake 为空：real={len(real_imgs)} fake={len(fake_imgs)}")

    # ===== 先平衡：fake 下采样 =====
    rng = random.Random(args.seed + 999)
    rng.shuffle(fake_imgs)

    target_fake = int(len(real_imgs) * args.fake_multiplier)
    if target_fake <= 0:
        raise ValueError("fake_multiplier 导致 target_fake<=0")

    if target_fake > len(fake_imgs):
        print(f"[WARN] fake 数量不足以达到目标：target_fake={target_fake} > {len(fake_imgs)}，将使用全部 fake")
        fake_selected = fake_imgs
    else:
        fake_selected = fake_imgs[:target_fake]

    # ===== 再划分：分别对 real / fake 划分，保证比例一致 =====
    real_train, real_val, real_test = split_items(real_imgs, args.train_ratio, args.val_ratio, args.seed)
    fake_train, fake_val, fake_test = split_items(fake_selected, args.train_ratio, args.val_ratio, args.seed + 1)

    # ===== 导出 =====
    export(real_train, dataset_root / "train" / "real", args.mode)
    export(real_val, dataset_root / "val" / "real", args.mode)
    export(real_test, dataset_root / "test" / "real", args.mode)

    export(fake_train, dataset_root / "train" / "fake", args.mode)
    export(fake_val, dataset_root / "val" / "fake", args.mode)
    export(fake_test, dataset_root / "test" / "fake", args.mode)

    print("\n✅ FF++ 平衡划分完成")
    print(f"输入：{src_root.resolve()}")
    print(f"输出：{dataset_root.resolve()}")
    print(f"源数据：real={len(real_imgs)} fake={len(fake_imgs)}")
    print(f"抽样：fake_selected={len(fake_selected)} (fake_multiplier={args.fake_multiplier})")
    print(f"train: real={len(real_train)} fake={len(fake_train)}")
    print(f"val  : real={len(real_val)} fake={len(fake_val)}")
    print(f"test : real={len(real_test)} fake={len(fake_test)}")
    print(f"mode={args.mode}, seed={args.seed}, ratio={args.train_ratio}/{args.val_ratio}/{1-args.train_ratio-args.val_ratio:.1f}")


if __name__ == "__main__":
    main()
