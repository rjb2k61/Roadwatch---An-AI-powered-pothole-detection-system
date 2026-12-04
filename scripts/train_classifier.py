"""
Train Stage A Baseline Classifier (MobileNetV2 Transfer Learning) on `data/processed_cls/`.

Runs two experiments (Plan Section 8.5 #2):
1. `no_aug`: Resize + Normalize only
2. `with_aug`: Flip, ColorJitter, and Rotation augmentations on training split only

Evaluates both on untouched `data/processed_cls/test`, saves best augmented model
weights to `models/classifier_mobilenetv2.pt`, and writes measured metrics to
`data/metrics_classifier.json`.
"""

import copy
import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder


class CachedImageDataset(Dataset):
    """Preloads and pre-resizes images to 256x256 in RAM so CPU epochs take ~1-2s."""

    def __init__(self, root: Path, transform):
        base = ImageFolder(root)
        self.class_to_idx = base.class_to_idx
        self.transform = transform
        self.items = []
        for path, label in base.samples:
            with Image.open(path) as im:
                rgb = im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            self.items.append((rgb, label))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img, label = self.items[idx]
        return self.transform(img), label


REPO_ROOT = Path(__file__).resolve().parent.parent
CLS_DIR = REPO_ROOT / "data" / "processed_cls"
MODELS_DIR = REPO_ROOT / "models"
OUT_METRICS = REPO_ROOT / "data" / "metrics_classifier.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model() -> nn.Module:
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 2)
    return model


def evaluate_model(model: nn.Module, loader: DataLoader, device: str) -> Dict[str, object]:
    model.eval()
    y_true, y_pred, y_prob = [], [], []
    t0 = time.perf_counter()
    n_samples = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(preds.tolist())
            y_prob.extend(probs.tolist())
            n_samples += len(labels)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, pos_label=1, average="binary", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = 0.0

    return {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        "cpu_latency_ms": round(elapsed_ms / max(1, n_samples), 2),
        "num_samples": n_samples,
    }


def train_experiment(
    name: str,
    use_aug: bool,
    head_epochs: int,
    finetune_epochs: int,
    batch_size: int = 32,
) -> Tuple[nn.Module, Dict[str, object]]:
    print(f"\n=== Classifier Experiment: {name} (use_aug={use_aug}) ===")
    set_seed(42)
    device = "cpu"

    if use_aug:
        train_tf = T.Compose(
            [
                T.Resize((224, 224)),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                T.RandomRotation(degrees=10),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    else:
        train_tf = T.Compose(
            [
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    eval_tf = T.Compose(
        [
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    train_ds = CachedImageDataset(CLS_DIR / "train", transform=train_tf)
    val_ds = CachedImageDataset(CLS_DIR / "val", transform=eval_tf)
    test_ds = CachedImageDataset(CLS_DIR / "test", transform=eval_tf)
    assert train_ds.class_to_idx == {"normal": 0, "pothole": 1}, train_ds.class_to_idx

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()

    # Step 1: Freeze backbone and train classification head
    for param in model.features.parameters():
        param.requires_grad = False
    optimizer = torch.optim.Adam(model.classifier.parameters(), lr=1e-3)

    best_val_score = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, head_epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)

        val_m = evaluate_model(model, val_loader, device)
        print(
            f"  [Head {epoch}/{head_epochs}] loss={total_loss/len(train_ds):.4f} "
            f"val_acc={val_m['accuracy']:.4f} val_rec={val_m['recall']:.4f} val_f1={val_m['f1']:.4f}"
        )
        if val_m["f1"] >= best_val_score:
            best_val_score = float(val_m["f1"])
            best_state = copy.deepcopy(model.state_dict())

    # Step 2: Unfreeze last 4 feature blocks and fine-tune with low lr
    for block in model.features[-4:]:
        for param in block.parameters():
            param.requires_grad = True
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4
    )

    for epoch in range(1, finetune_epochs + 1):
        model.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)

        val_m = evaluate_model(model, val_loader, device)
        print(
            f"  [Finetune {epoch}/{finetune_epochs}] loss={total_loss/len(train_ds):.4f} "
            f"val_acc={val_m['accuracy']:.4f} val_rec={val_m['recall']:.4f} val_f1={val_m['f1']:.4f}"
        )
        if val_m["f1"] >= best_val_score:
            best_val_score = float(val_m["f1"])
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    val_final = evaluate_model(model, val_loader, device)
    test_final = evaluate_model(model, test_loader, device)
    print(f"  -> Test Metrics ({name}): {test_final}")

    return model, {"val": val_final, "test": test_final}


def main() -> None:
    torch.set_num_threads(12)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    _, res_no_aug = train_experiment(
        name="mobilenetv2_no_aug",
        use_aug=False,
        head_epochs=4,
        finetune_epochs=5,
    )
    model_aug, res_aug = train_experiment(
        name="mobilenetv2_with_aug",
        use_aug=True,
        head_epochs=5,
        finetune_epochs=6,
    )

    weights_path = MODELS_DIR / "classifier_mobilenetv2.pt"
    torch.save(model_aug.state_dict(), weights_path)
    print(f"\nSaved MobileNetV2 weights -> {weights_path}")

    payload = {
        "model": "MobileNetV2 (ImageNet1K_V1 transfer learning)",
        "weights_path": "models/classifier_mobilenetv2.pt",
        "no_aug": res_no_aug,
        "with_aug": res_aug,
    }
    OUT_METRICS.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved classifier metrics -> {OUT_METRICS}")


if __name__ == "__main__":
    main()
