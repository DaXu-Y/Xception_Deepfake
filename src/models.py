# models.py
import torch
import torch.nn as nn
import timm


class DeepfakeBinary(nn.Module):
    """
    通用二分类模型封装：
    - 支持 xception / resnet50 / densenet121
    - 输出：logit (B,1)
    - backbone: 提取特征（num_classes=0 + global_pool='avg'）
    - head: Dropout + Linear -> 1
    """
    def __init__(
        self,
        model_name: str = "xception",
        pretrained: bool = True,
        drop_rate: float = 0.2,
    ):
        super().__init__()

        # 统一模型名（避免 timm 的 deprecated mapping 警告）
        name_map = {
            "xception": "legacy_xception",
            "legacy_xception": "legacy_xception",
            "resnet50": "resnet50",
            "densenet121": "densenet121",
        }
        if model_name not in name_map:
            raise ValueError(
                f"Unsupported model_name={model_name}. "
                f"Choose from {list(name_map.keys())}"
            )

        self.model_name = model_name
        timm_name = name_map[model_name]

        # backbone 输出特征向量 (B, C)
        self.backbone = timm.create_model(
            timm_name,
            pretrained=pretrained,
            num_classes=0,      # 去掉分类头，输出特征
            global_pool="avg"   # 全局平均池化 -> (B, C)
        )

        feat_dim = self.backbone.num_features

        # 二分类 head -> (B,1)
        self.head = nn.Sequential(
            nn.Dropout(p=drop_rate),
            nn.Linear(feat_dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)      # (B, C)
        logit = self.head(feat)      # (B, 1)
        return logit


# -------------------------
# 为了兼容你原来的 train.py（如果里面写死了 XceptionBinary）
# 这里保留同名类：XceptionBinary = DeepfakeBinary(xception)
# -------------------------
class XceptionBinary(DeepfakeBinary):
    """
    兼容旧接口：默认就是 xception 二分类
    """
    def __init__(self, pretrained: bool = True, drop_rate: float = 0.2):
        super().__init__(model_name="xception", pretrained=pretrained, drop_rate=drop_rate)


class ResNet50Binary(DeepfakeBinary):
    """
    ResNet50 二分类
    """
    def __init__(self, pretrained: bool = True, drop_rate: float = 0.2):
        super().__init__(model_name="resnet50", pretrained=pretrained, drop_rate=drop_rate)


class DenseNet121Binary(DeepfakeBinary):
    """
    DenseNet121 二分类
    """
    def __init__(self, pretrained: bool = True, drop_rate: float = 0.2):
        super().__init__(model_name="densenet121", pretrained=pretrained, drop_rate=drop_rate)


def freeze_backbone(model: nn.Module):
    """
    冻结 backbone 参数（head 仍可训练）
    兼容 DeepfakeBinary / XceptionBinary 等
    """
    if not hasattr(model, "backbone"):
        raise AttributeError("model has no attribute 'backbone'")
    for p in model.backbone.parameters():
        p.requires_grad = False


def unfreeze_backbone(model: nn.Module):
    """
    解冻 backbone 参数
    """
    if not hasattr(model, "backbone"):
        raise AttributeError("model has no attribute 'backbone'")
    for p in model.backbone.parameters():
        p.requires_grad = True