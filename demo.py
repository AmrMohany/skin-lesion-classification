"""Classify one dermoscopic image using the trained research model."""

import argparse
from pathlib import Path

DEFAULT_CHECKPOINT = (
    Path(__file__).resolve().parent / "runs" / "fine-tuning" / "combined-17" / "best.pt"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to one dermoscopic image.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="Path to a trusted experiment checkpoint.")
    args = parser.parse_args()
    for label, path in (("Image", args.image), ("Checkpoint", args.checkpoint)):
        if not path.is_file():
            parser.error(f"{label} file not found: {path}")

    import torch
    from PIL import Image
    from model_utils import model_for, preprocess

    torch.set_num_threads(min(4, torch.get_num_threads()))
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = model_for(False)
    model.load_state_dict(state["state"])
    model.eval()

    try:
        with Image.open(args.image) as image:
            batch = preprocess(state["size"])(image.convert("RGB")).unsqueeze(0)
    except (OSError, ValueError) as error:
        parser.error(f"Could not read image {args.image}: {error}")

    with torch.inference_mode():
        score = model(batch).softmax(1)[0, 1].item()

    threshold = state["threshold"]
    prediction = "Melanoma" if score >= threshold else "Nevus"
    print(f"Prediction: {prediction}")
    print(f"Melanoma score: {score:.4f}")
    print(f"Threshold: {threshold:.4f}")


if __name__ == "__main__":
    main()
