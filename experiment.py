import argparse
import hashlib
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, roc_auc_score, roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from model_utils import model_for, preprocess

VARIANTS = {
    "baseline": (False, False),
    "weighted": (True, False),
    "photometric": (False, True),
    "combined": (True, True),
}


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class Dermoscopy(Dataset):
    def __init__(self, table, transform):
        self.table = table
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]
        with Image.open(row.path) as image:
            return self.transform(image.convert("RGB")), int(row.label)


def read_split(root, name):
    table = pd.read_csv(root / f"{name}.csv", dtype={"image_id": str, "group": str})
    if table[["image_id", "group", "path", "label"]].isna().any().any():
        raise ValueError(f"{name} has missing fields.")
    if table.image_id.duplicated().any() or set(table.label) != {0, 1}:
        raise ValueError(f"{name} needs unique image IDs and both binary labels.")
    if table.groupby("group").label.nunique().max() != 1:
        raise ValueError(f"{name} has conflicting labels for a lesion group.")
    return table


def loader(table, args, training=False, photometric=False):
    return DataLoader(Dermoscopy(table, preprocess(args.size, training, photometric)),
                      batch_size=args.batch, shuffle=training, num_workers=args.workers)


@torch.inference_mode()
def predict(model, batches, device):
    model.eval()
    scores = [model(images.to(device)).softmax(1)[:, 1].cpu().numpy()
              for images, _ in batches]
    return np.concatenate(scores)


def train(args, device):
    train_table = read_split(args.manifests, "train")
    val_table = read_split(args.manifests, "val")
    if set(train_table.group) & set(val_table.group):
        raise ValueError("A source lesion appears in both training and validation.")
    weighted, photometric = VARIANTS[args.variant]
    model = model_for(not args.no_pretrained).to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    counts = np.bincount(train_table.label, minlength=2)
    weights = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights if weighted else None)
    batches = loader(train_table, args, training=True, photometric=photometric)
    validation = loader(val_table, args)
    best = -1.0
    history = []
    args.out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, (images, labels) in enumerate(batches, 1):
            images = images.to(device, memory_format=torch.channels_last)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
            if step % 40 == 0:
                print(f"epoch {epoch}: trained {step}/{len(batches)} batches", flush=True)
        scores = predict(model, validation, device)
        auc = roc_auc_score(val_table.label, scores)
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_table),
                        "validation_auroc": auc})
        print(f"epoch {epoch}: validation AUROC {auc:.4f}", flush=True)
        if auc > best:
            best = auc
            fpr, tpr, thresholds = roc_curve(val_table.label, scores)
            feasible = np.flatnonzero(tpr >= 0.90)
            index = feasible[np.argmin(fpr[feasible])]
            torch.save({
                "state": model.state_dict(), "variant": args.variant, "seed": args.seed,
                "threshold": float(thresholds[index]), "size": args.size, "epoch": epoch,
                "batch": args.batch, "epochs": args.epochs, "lr": args.lr,
                "pretrained": not args.no_pretrained,
                "source_hashes": {key: file_hash(args.manifests / f"{key}.csv")
                                  for key in ("train", "val")},
            }, args.out / "best.pt")
    pd.DataFrame(history).to_csv(args.out / "training.csv", index=False)


def gradcam(model, image, size, device):
    features = []
    with model.features[-1].register_forward_hook(lambda _, inputs, output: features.append(output)):
        logits = model(preprocess(size)(image).unsqueeze(0).to(device))
    gradient, = torch.autograd.grad(logits[0, 1], features[0])
    heat = (features[0] * gradient.mean(dim=(2, 3), keepdim=True)).sum(dim=1).relu()
    heat = heat.detach()[0].cpu().numpy()
    if heat.max() > 0:
        heat /= heat.max()
    return heat


def read_evaluation_split(args):
    table = read_split(args.manifests, args.split)
    if args.split == "internal":
        for name in ("train", "val"):
            if set(table.group) & set(read_split(args.manifests, name).group):
                raise ValueError(f"Internal lesions overlap with {name}.")
    if args.split == "external":
        audit = pd.read_csv(args.manifests / "near_duplicate_candidates.csv")
        if not audit.empty:
            review_path = args.manifests / "near_duplicate_review.csv"
            if not review_path.exists():
                raise ValueError("Review the listed external duplicate candidates before evaluation.")
            review = pd.read_csv(review_path)
            keys = ["ph2_image", "ham_image"]
            if review.duplicated(keys).any() or not review.decision.isin(["keep", "exclude"]).all():
                raise ValueError("Each review pair needs one keep or exclude decision.")
            merged = audit.merge(review[keys + ["decision"]], on=keys, how="outer", indicator=True)
            if not merged["_merge"].eq("both").all():
                raise ValueError("Review must cover exactly the listed external candidate pairs.")
            excluded = review.loc[review.decision.eq("exclude"), "ph2_image"]
            table = table[~table.image_id.isin(excluded)].copy()
            if table.label.nunique() != 2:
                raise ValueError("External exclusions removed an entire class.")
    return table


def evaluate(args, device, prepared_scores=None):
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    args.size = state["size"]
    for name, digest in state["source_hashes"].items():
        if file_hash(args.manifests / f"{name}.csv") != digest:
            raise ValueError(f"The {name} manifest differs from the checkpoint's source data.")
    table = read_evaluation_split(args)
    model = model_for(False).to(device).eval()
    model.load_state_dict(state["state"])
    scores = prepared_scores if prepared_scores is not None else predict(model, loader(table, args), device)
    threshold = state["threshold"]
    table["melanoma_score"] = scores
    table["prediction"] = (scores >= threshold).astype(int)
    y = table.label
    pred = table.prediction
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "split": args.split, "variant": state["variant"], "seed": state["seed"],
        "n": len(table), "threshold": threshold, "auroc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
        "checkpoint_sha256": file_hash(args.checkpoint),
        "manifest_sha256": hashlib.sha256(
            table[["image_id", "group", "label", "path"]].to_csv(index=False).encode()
        ).hexdigest(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "predictions.csv", index=False)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    ConfusionMatrixDisplay.from_predictions(y, pred, labels=[0, 1],
                                           display_labels=["Nevus", "Melanoma"], colorbar=False)
    plt.savefig(args.out / "confusion.png", dpi=150, bbox_inches="tight")
    plt.close()
    for label, group in table.groupby("label"):
        row = group.sort_values("image_id").iloc[0]
        with Image.open(row.path) as original:
            image = original.convert("RGB").resize((args.size, args.size))
        heat = gradcam(model, image, args.size, device)
        fig, axes = plt.subplots(1, 2, figsize=(6, 3))
        for ax in axes:
            ax.imshow(image)
            ax.axis("off")
        axes[1].imshow(heat, cmap="jet", alpha=0.40, vmin=0, vmax=1,
                       extent=(0, args.size, args.size, 0), interpolation="bilinear")
        axes[0].set_title(row.image_id)
        axes[1].set_title(f"Melanoma score {row.melanoma_score:.3f}")
        fig.savefig(args.out / f"gradcam_label_{label}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate an EfficientNet-B0 experiment.")
    commands = parser.add_subparsers(dest="action", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--variant", choices=VARIANTS, required=True)
    fit.add_argument("--seed", type=int, default=17)
    fit.add_argument("--epochs", type=int, default=12)
    fit.add_argument("--size", type=int, default=224)
    fit.add_argument("--lr", type=float, default=0.0003)
    fit.add_argument("--no-pretrained", action="store_true")
    test = commands.add_parser("evaluate")
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--split", choices=["internal", "external"], required=True)
    for command in (fit, test):
        command.add_argument("--manifests", type=Path, default=Path("data/manifests"))
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--batch", type=int, default=16)
        command.add_argument("--workers", type=int, default=0)
        command.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    if args.action == "train":
        if min(args.epochs, args.batch) < 1 or args.size < 32 or args.lr <= 0:
            parser.error("Use positive epochs, batch size, learning rate, and image size >= 32.")
        seed_all(args.seed)
        train(args, device)
    else:
        evaluate(args, device)


if __name__ == "__main__":
    main()
