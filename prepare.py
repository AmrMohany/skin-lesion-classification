import argparse
import hashlib
import random
import re
from pathlib import Path

import pandas as pd
from PIL import Image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def image_index(root):
    images = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or "__MACOSX" in path.parts:
            continue
        # PH2 includes segmentation masks and dermoscopic originals.
        if re.fullmatch(r"IMD\d+", path.stem, re.IGNORECASE):
            if not any(part.lower().endswith("_dermoscopic_image") for part in path.parts):
                continue
        key = path.stem.upper()
        if key in images:
            raise ValueError(f"Duplicate image name: {images[key]} and {path}")
        images[key] = path.resolve().as_posix()
    return images


def ham_rows(root):
    tables = sorted(root.rglob("HAM10000_metadata.*"))
    if len(tables) != 1:
        raise ValueError("Place one HAM10000_metadata.csv or .tab in the HAM folder.")
    table = pd.read_csv(tables[0], sep=None, engine="python")
    table = table.loc[table.dx.isin(["nv", "mel"]), ["image_id", "lesion_id", "dx"]].copy()
    table.columns = ["image_id", "group", "dx"]
    if table.isna().any().any() or table.image_id.duplicated().any():
        raise ValueError("HAM metadata contains missing fields or duplicate image IDs.")
    table["label"] = table.pop("dx").map({"nv": 0, "mel": 1})
    return table


def ph2_rows(root):
    tables = sorted(path for path in root.rglob("*") if path.is_file() and (
        path.stem.lower() in {"ph2_dataset", "ph2 dataset"}
        or "dermoscopic features" in path.stem.lower()
    ) and path.suffix.lower() in {".txt", ".xls", ".xlsx"})
    if not tables:
        raise ValueError("Place the original PH2 annotation spreadsheet or PH2_dataset.txt with the images.")
    table_path = min(tables, key=lambda path: path.suffix.lower() == ".txt")
    codes = {"0": 0, "1": 0, "2": 1, "common nevus": 0,
             "atypical nevus": 0, "melanoma": 1}
    rows = []
    if table_path.suffix.lower() == ".txt":
        for line in table_path.read_text(encoding="latin-1").splitlines():
            fields = [value.strip() for value in line.split("||")]
            if len(fields) >= 4 and re.fullmatch(r"IMD\d+", fields[1], re.IGNORECASE):
                sample = fields[1].upper()
                diagnosis = fields[3]
                if diagnosis not in codes:
                    raise ValueError(f"Unknown PH2 clinical diagnosis for {sample}: {diagnosis!r}")
                rows.append((sample, sample, codes[diagnosis]))
    else:
        sheet = pd.read_excel(table_path, header=None)
        header = next((i for i, row in sheet.iterrows() if any(
            "clinical diagnosis" in str(value).lower() for value in row
        )), None)
        if header is None:
            raise ValueError("PH2 spreadsheet lacks the Clinical Diagnosis column.")
        diagnosis = next(i for i, value in enumerate(sheet.iloc[header])
                         if "clinical diagnosis" in str(value).lower())
        names = {"common nevus", "atypical nevus", "melanoma"}
        marked = {}
        for index in (header, header + 1):
            if index < len(sheet):
                marked.update({i: str(value).strip().lower()
                               for i, value in enumerate(sheet.iloc[index])
                               if str(value).strip().lower() in names})
        for _, row in sheet.iloc[header + 1:].iterrows():
            ids = [value.strip().upper() for value in row if isinstance(value, str)
                   and re.fullmatch(r"IMD\d+", value.strip(), re.IGNORECASE)]
            if not ids:
                continue
            raw = str(row.iloc[diagnosis]).strip().lower().removesuffix(".0")
            if len(marked) == 3:
                matches = [name for index, name in marked.items()
                           if str(row.iloc[index]).strip().lower() in {"x", "1", "1.0", "yes"}]
                if len(matches) == 1:
                    raw = matches[0]
            if raw not in codes:
                raise ValueError(f"Unknown PH2 clinical diagnosis for {ids[0]}: {raw!r}")
            rows.append((ids[0], ids[0], codes[raw]))
    table = pd.DataFrame(rows, columns=["image_id", "group", "label"])
    if table.image_id.duplicated().any() or table.label.value_counts().to_dict() != {0: 160, 1: 40}:
        raise ValueError("Expected 200 unique PH2 records (160 nevi, 40 melanomas).")
    return table

def fingerprint(path):
    with Image.open(path) as original:
        rgb = original.convert("RGB")
        prefix = f"{rgb.width}x{rgb.height}:".encode()
        exact = hashlib.sha256(prefix + rgb.tobytes()).hexdigest()
        gray = list(rgb.convert("L").resize((9, 8), Image.Resampling.LANCZOS).getdata())
    dhash = 0
    for row in range(8):
        for col in range(8):
            index = row * 9 + col
            dhash = (dhash << 1) | int(gray[index] > gray[index + 1])
    return exact, dhash


def attach_images(rows, root):
    paths = image_index(root)
    rows["path"] = rows.image_id.str.upper().map(paths)
    if rows.path.isna().any():
        examples = rows.loc[rows.path.isna(), "image_id"].head().tolist()
        raise ValueError(f"Missing images in {root}: {examples}")
    fingerprints = [fingerprint(path) for path in rows.path]
    rows["sha256"], rows["dhash"] = zip(*fingerprints)
    return rows


def split_ham(ham, seed):
    if ham.groupby("group").label.nunique().max() != 1:
        raise ValueError("Conflicting HAM labels for a lesion group.")
    groups = ham[["group", "label"]].drop_duplicates()
    rng = random.Random(seed)
    members = {"train": [], "val": [], "internal": []}
    for _, part in groups.groupby("label"):
        identifiers = sorted(part.group)
        if len(identifiers) < 7:
            raise ValueError("Each class needs at least seven lesion groups for splitting.")
        rng.shuffle(identifiers)
        holdout = round(len(identifiers) * 0.15)
        members["val"].extend(identifiers[:holdout])
        members["internal"].extend(identifiers[holdout:2 * holdout])
        members["train"].extend(identifiers[2 * holdout:])
    return {name: ham[ham.group.isin(ids)].copy() for name, ids in members.items()}

def write_manifest(root, name, table):
    table[["image_id", "group", "label", "path"]].to_csv(root / f"{name}.csv", index=False)
    print(f"{name}: {len(table)} images, {table.group.nunique()} groups, {int(table.label.sum())} melanomas")


def main():
    parser = argparse.ArgumentParser(description="Build audited HAM10000 and PH2 manifests.")
    parser.add_argument("--ham", type=Path, default=Path("data/ham"))
    parser.add_argument("--ph2", type=Path, default=Path("data/ph2"))
    parser.add_argument("--out", type=Path, default=Path("data/manifests"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source-only", action="store_true")
    args = parser.parse_args()
    ham = attach_images(ham_rows(args.ham), args.ham)

    if ham.groupby("sha256").label.nunique().max() != 1:
        raise ValueError("Identical HAM images have conflicting labels.")
    # Keep only one record per exact decoded image before splitting.
    ham = ham.drop_duplicates("sha256").copy()
    splits = split_ham(ham, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in splits.items():
        write_manifest(args.out, name, table)
    if args.source_only:
        return
    ph2 = attach_images(ph2_rows(args.ph2), args.ph2)
    excluded = set(ph2.loc[ph2.sha256.isin(ham.sha256), "image_id"])
    ph2 = ph2[~ph2.image_id.isin(excluded)].drop_duplicates("sha256")
    if ph2.label.nunique() != 2:
        raise ValueError("External cohort lost a class during deduplication.")
    near = []
    for target in ph2.itertuples():
        for source in ham[["image_id", "dhash"]].itertuples(index=False):
            distance = (int(target.dhash) ^ int(source.dhash)).bit_count()
            if distance <= 4:
                near.append((target.image_id, source.image_id, distance))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(near, columns=["ph2_image", "ham_image", "hamming"]).to_csv(
        args.out / "near_duplicate_candidates.csv", index=False)
    pd.DataFrame({"ph2_image": sorted(excluded)}).to_csv(
        args.out / "excluded_external_exact_duplicates.csv", index=False)
    write_manifest(args.out, "external", ph2)
    print(f"External exact exclusions: {len(excluded)}. Near-duplicate candidates: {len(near)}.")


if __name__ == "__main__":
    main()
