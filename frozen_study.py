"""Run all 12 frozen-encoder experiments with shared image embeddings."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from experiment import (
    VARIANTS, evaluate, file_hash, model_for, preprocess, read_evaluation_split,
    read_split, seed_all,
)

SEEDS = (17, 29, 43)


class TrainingViews(Dataset):
    def __init__(self, table, size):
        self.paths = table.path.tolist()
        self.resize = transforms.Resize((size, size), antialias=True)
        self.photometric = transforms.RandomApply([
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
            transforms.RandomAutocontrast(p=0.20),
        ], p=0.8)
        self.normalize = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from PIL import Image
        from torchvision.transforms import functional as F

        with Image.open(self.paths[index]) as original:
            image = self.resize(original.convert("RGB"))
        if torch.rand(()) < 0.5:
            image = F.hflip(image)
        if torch.rand(()) < 0.5:
            image = F.vflip(image)
        return torch.stack([self.normalize(image), self.normalize(self.photometric(image))])


@torch.inference_mode()
def encode(model, batches, training=False, description="Encoding"):
    outputs = []
    for i, batch in enumerate(batches, 1):
        images = batch.flatten(0, 1) if training else batch[0]
        images = images.contiguous(memory_format=torch.channels_last)
        vectors = model.avgpool(model.features(images)).flatten(1)
        outputs.append(vectors.reshape(-1, 2, vectors.size(1)) if training else vectors)
        if i == len(batches) or i % 20 == 0:
            print(f"{description}: {i}/{len(batches)} batches", flush=True)
    # Clone outside inference mode at the call site for tensors used by backward.
    return torch.cat(outputs)


def cached_encode(path, model, batches, description, training=False):
    if path.exists():
        print(f"Loading {description} embeddings", flush=True)
        return torch.load(path, weights_only=True)
    features = encode(model, batches, training=training, description=description).clone()
    temporary = path.with_suffix(".tmp")
    torch.save(features, temporary)
    temporary.replace(path)
    return features


def train_head(args, model, features, validation, labels, val_labels, variant, seed, config):
    directory = args.out / f"{variant}-{seed}"
    directory.mkdir(exist_ok=True)
    checkpoint = directory / "best.pt"
    history_file = directory / "training.csv"
    if checkpoint.exists() and history_file.exists():
        print(f"Using existing {variant}-{seed} checkpoint", flush=True)
        return checkpoint
    seed_all(seed)
    head = nn.Sequential(nn.Dropout(0.2), nn.Linear(features.shape[-1], 2))
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr)
    weighted, photometric = VARIANTS[variant]
    counts = torch.bincount(labels).float()
    criterion = nn.CrossEntropyLoss(weight=len(labels)/(2 * counts) if weighted else None)
    view = features[:, int(photometric)].contiguous()
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        loss_sum = 0.0
        for indexes in torch.randperm(len(labels)).split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(view[indexes]), labels[indexes])
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(indexes)
        head.eval()
        with torch.inference_mode():
            scores = head(validation).softmax(1)[:, 1].numpy()
        auc = roc_auc_score(val_labels, scores)
        history.append({"epoch": epoch, "train_loss": loss_sum / len(labels), "validation_auroc": auc})
        if auc > best:
            best = auc
            fpr, tpr, thresholds = roc_curve(val_labels, scores)
            feasible = np.flatnonzero(tpr >= 0.90)
            index = feasible[np.argmin(fpr[feasible])]
            model.classifier.load_state_dict(head.state_dict())
            torch.save({
                "state": model.state_dict(), "variant": variant, "seed": seed,
                "threshold": float(thresholds[index]), "size": args.size, "epoch": epoch,
                "batch": args.batch, "epochs": args.epochs, "lr": args.lr, "pretrained": True,
                "source_hashes": config["source_hashes"], "frozen_encoder": True,
            }, checkpoint)
    pd.DataFrame(history).to_csv(history_file, index=False)
    print(f"{variant}-{seed}: best validation AUROC {best:.4f}", flush=True)
    return checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, default=Path("data/manifests"))
    parser.add_argument("--out", type=Path, default=Path("runs/study"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads) < 1 or args.size < 32 or args.lr <= 0:
        parser.error("Use positive epochs, batch size, threads, and learning rate with size >= 32.")
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "architecture": "ImageNet EfficientNet-B0 frozen encoder",
        "epochs": args.epochs, "batch": args.batch, "size": args.size, "lr": args.lr,
        "view_seed": 101, "variants": list(VARIANTS), "seeds": list(SEEDS),
        "source_hashes": {key: file_hash(args.manifests / f"{key}.csv") for key in ("train", "val")},
        "test_manifest_hashes": {key: file_hash(args.manifests / f"{key}.csv")
                                 for key in ("internal", "external", "near_duplicate_candidates")},
        "audit_hash": file_hash(args.manifests / "near_duplicate_review.csv")
                      if (args.manifests / "near_duplicate_review.csv").is_file() else None,
    }
    config_path = args.out / "study-config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Existing study uses different data or settings. Choose a new output directory.")
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    seed_all(config["view_seed"])
    source = read_split(args.manifests, "train")
    val = read_split(args.manifests, "val")
    if set(source.group) & set(val.group):
        raise ValueError("A lesion appears in both training and validation.")
    model = model_for(True).eval().to(memory_format=torch.channels_last)
    train_features = cached_encode(
        args.out / "train-features.pt", model,
        DataLoader(TrainingViews(source, args.size), batch_size=args.batch),
        "Training views", training=True,
    )
    from experiment import Dermoscopy

    def test_batches(table):
        return DataLoader(Dermoscopy(table, preprocess(args.size)), batch_size=args.batch)

    val_features = cached_encode(args.out / "val-features.pt", model, test_batches(val), "Validation")
    labels = torch.tensor(source.label.to_numpy(), dtype=torch.long)
    val_labels = val.label.to_numpy()
    checkpoints = [
        train_head(args, model, train_features, val_features, labels, val_labels, variant, seed, config)
        for variant in VARIANTS for seed in SEEDS
    ]

    for split in ("internal", "external"):
        split_args = SimpleNamespace(manifests=args.manifests, split=split)
        table = read_evaluation_split(split_args)
        embeddings = cached_encode(args.out / f"{split}-features.pt", model, test_batches(table), split)
        for checkpoint in checkpoints:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state["state"])
            with torch.inference_mode():
                scores = model.classifier(embeddings).softmax(1)[:, 1].numpy()
            eval_args = SimpleNamespace(
                **vars(split_args), checkpoint=checkpoint, out=checkpoint.parent / split,
                batch=args.batch, workers=0,
            )
            evaluate(eval_args, torch.device("cpu"), prepared_scores=scores)


if __name__ == "__main__":
    main()
