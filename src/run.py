# run.py
import os
import yaml
import argparse
import subprocess


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _require(cfg: dict, key: str):
    if key not in cfg:
        raise KeyError(f"Config missing key: {key}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="src/configs/xception.yaml", help="path to yaml config")
    args = parser.parse_args()

    # 统一把 config 路径变成绝对路径（避免工作目录导致找不到文件）
    cfg_path = os.path.abspath(args.config)
    if not os.path.exists(cfg_path):
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    cfg = load_cfg(cfg_path)

    # 必备字段校验
    _require(cfg, "seed")
    _require(cfg, "model")
    _require(cfg, "data")
    _require(cfg, "train")
    _require(cfg, "output")

    for k in ["root", "img_size", "batch_size", "num_workers"]:
        _require(cfg["data"], k)
    for k in ["epochs", "lr", "weight_decay", "freeze_epochs", "drop_rate"]:
        _require(cfg["train"], k)
    _require(cfg["output"], "dir")

    # 建议：Windows 上先用 num_workers=0 跑通
    # 你也可以在 yaml 里写 num_workers: 0 来避免 spawn 导致的卡顿
    cmd = [
        "python", "src/train.py",

        "--seed", str(cfg["seed"]),
        "--model", str(cfg["model"]),

        "--data_root", str(cfg["data"]["root"]),
        "--img_size", str(cfg["data"]["img_size"]),
        "--batch_size", str(cfg["data"]["batch_size"]),
        "--num_workers", str(cfg["data"]["num_workers"]),

        "--epochs", str(cfg["train"]["epochs"]),
        "--lr", str(cfg["train"]["lr"]),
        "--weight_decay", str(cfg["train"]["weight_decay"]),
        "--freeze_epochs", str(cfg["train"]["freeze_epochs"]),
        "--drop_rate", str(cfg["train"]["drop_rate"]),

        "--out_dir", str(cfg["output"]["dir"]),
    ]

    print("Config:", cfg_path)
    print("Running command:")
    print(" ".join(cmd))

    # check=True：训练脚本报错时，run.py 也会返回非 0，方便你定位问题
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()