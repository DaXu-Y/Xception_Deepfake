import argparse
import shutil
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def safe_copy(src: Path, dst: Path, mode: str):
    """
    mode:
      - copy: 复制文件（最稳）
      - hardlink: 硬链接（快、省空间；要求同一磁盘分区，Windows支持）
    """
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        # 若已存在先删掉（避免link失败）
        if dst.exists():
            dst.unlink()
        dst.hardlink_to(src)
    else:
        raise ValueError(f"Unknown mode: {mode}")


def collect_images(frames_root: Path):
    # 递归收集 frames_root 下所有图片
    return [p for p in frames_root.rglob("*") if is_image(p)]


def export_class(src_roots, out_dir: Path, prefix: str, start_idx: int, digits: int, mode: str):
    """
    从多个 frames 根目录收集图片，导出到 out_dir
    文件名：{prefix}{index:0{digits}d}{ext}
    """
    ensure_dir(out_dir)
    idx = start_idx
    total = 0

    for root in src_roots:
        root = Path(root)
        if not root.exists():
            print(f"[WARN] 路径不存在，跳过：{root}")
            continue

        imgs = collect_images(root)
        print(f"[INFO] 扫描到 {len(imgs)} 张图片：{root}")

        for p in imgs:
            out_name = f"{prefix}{idx:0{digits}d}{p.suffix.lower()}"
            out_path = out_dir / out_name
            safe_copy(p, out_path, mode)
            idx += 1
            total += 1

    return total, idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_root", type=str, required=True, help="输出目录，生成 real/ fake/")
    parser.add_argument("--mode", type=str, default="copy", choices=["copy", "hardlink"],
                        help="copy=复制（稳） hardlink=硬链接（快、省空间，同盘）")
    parser.add_argument("--digits", type=int, default=8, help="编号位数，默认8：00000000")
    args = parser.parse_args()

    out_root = Path(args.out_root)
    out_real = out_root / "real"
    out_fake = out_root / "fake"

    # ===== 你给的 FF++ 真实路径（real）=====
    real_sources = [
        r"E:\datasets\DeepFake\FaceForensics++\original_sequences\actors\c23\frames",
        r"E:\datasets\DeepFake\FaceForensics++\original_sequences\youtube\c23\frames",
    ]

    # ===== 你给的 FF++ 伪造路径（fake）=====
    fake_sources = [
        r"E:\datasets\DeepFake\FaceForensics++\manipulated_sequences\DeepFakeDetection\c23\frames",
        r"E:\datasets\DeepFake\FaceForensics++\manipulated_sequences\Deepfakes\c23\frames",
        r"E:\datasets\DeepFake\FaceForensics++\manipulated_sequences\Face2Face\c23\frames",
        r"E:\datasets\DeepFake\FaceForensics++\manipulated_sequences\FaceShifter\c23\frames",
        r"E:\datasets\DeepFake\FaceForensics++\manipulated_sequences\FaceSwap\c23\frames",
        r"E:\datasets\DeepFake\FaceForensics++\manipulated_sequences\NeuralTextures\c23\frames",
    ]

    ensure_dir(out_real)
    ensure_dir(out_fake)

    print(f"[INFO] 输出目录：{out_root.resolve()}")
    print(f"[INFO] 导出方式：{args.mode}")

    # real、fake 各自从0编号（更清晰）
    total_real, next_real = export_class(
        src_roots=real_sources,
        out_dir=out_real,
        prefix="ffpp_real_",
        start_idx=0,
        digits=args.digits,
        mode=args.mode
    )

    total_fake, next_fake = export_class(
        src_roots=fake_sources,
        out_dir=out_fake,
        prefix="ffpp_fake_",
        start_idx=0,
        digits=args.digits,
        mode=args.mode
    )

    print("\n✅ 完成")
    print(f"real: {total_real} 张 -> {out_real.resolve()}")
    print(f"fake: {total_fake} 张 -> {out_fake.resolve()}")
    print(f"real 最后编号：{next_real-1}")
    print(f"fake 最后编号：{next_fake-1}")


if __name__ == "__main__":
    main()
