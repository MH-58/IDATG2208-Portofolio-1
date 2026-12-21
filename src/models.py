"""The CIFAR ResNet-18 and the CLIP wrapper."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from src.data import DATASETS
from src.utils import artifact_dir


class CifarResNet18(nn.Module):
    """torchvision resnet18, but with a 3x3 stem and no max-pool so it works on 32x32 images."""

    def __init__(self, num_classes):
        super().__init__()
        net = torchvision.models.resnet18(weights=None, num_classes=num_classes)
        net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        net.maxpool = nn.Identity()
        self.net = net

    def forward(self, x, return_feats=False):
        n = self.net
        x = n.relu(n.bn1(n.conv1(x)))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))
        feats = torch.flatten(n.avgpool(x), 1)  # 512-d penultimate features
        logits = n.fc(feats)
        return (logits, feats) if return_feats else logits


def checkpoint_path(dataset, seed):
    return artifact_dir("checkpoints", dataset) / f"resnet18_seed{seed}.pt"


def load_resnet(dataset, seed, device):
    path = checkpoint_path(dataset, seed)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Train it: python scripts/E/01_train_resnet.py --dataset {dataset} --seed {seed}")
    net = CifarResNet18(DATASETS[dataset]["num_classes"])
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.to(device).eval()


def make_resnet_fn(net, mean, std, device):
    """Returns fn(uint8 NHWC batch on gpu) -> (features, logits)."""
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def fn(xb):
        x = xb.permute(0, 3, 1, 2).float().div(255)
        x = (x - mean) / std
        logits, feats = net(x, return_feats=True)
        return feats, logits

    return fn


# ---------- CLIP ----------
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def load_clip(cfg, device):
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(cfg["clip"]["model"], pretrained=cfg["clip"]["pretrained"])
    tokenizer = open_clip.get_tokenizer(cfg["clip"]["model"])
    return model.to(device).eval(), tokenizer


@torch.no_grad()
def clip_text_features(model, tokenizer, classes, template, device):
    prompts = [template.format(c.replace("_", " ")) for c in classes]
    t = model.encode_text(tokenizer(prompts).to(device)).float()
    return F.normalize(t, dim=-1)


def make_clip_fn(model, text_feats, device):
    """Returns fn(uint8 NHWC batch on gpu) -> (normalised image embedding, zero-shot logits)."""
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    scale = model.logit_scale.exp().item()  # 100 for the openai model

    def fn(xb):
        x = xb.permute(0, 3, 1, 2).float().div(255)
        x = F.interpolate(x, size=224, mode="bicubic", align_corners=False).clamp(0, 1)  # resize on gpu
        x = (x - mean) / std
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            f = model.encode_image(x)
        f = F.normalize(f.float(), dim=-1)
        return f, scale * f @ text_feats.T

    return fn
