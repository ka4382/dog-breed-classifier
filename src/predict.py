"""Predict an image with the same RGB, resizing and scaling as training."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .model import SIZE, class_names, load_classifier


def preprocess(image):
    rgb = image.convert("RGB").resize(SIZE, Image.Resampling.NEAREST)
    return np.asarray(rgb, dtype=np.float32)[None, ...] / 255.0


def predict(model, image):
    scores = model(preprocess(image), training=False).numpy()[0]
    names = class_names()
    if scores.shape != (len(names),) or not np.isfinite(scores).all():
        raise ValueError("Invalid classifier output.")
    index = int(np.argmax(scores))
    return names[index], float(scores[index])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Your own JPEG or PNG image")
    args = parser.parse_args()
    with Image.open(args.image) as image:
        label, score = predict(load_classifier(), image)
    print(f"{label}  {score:.2%}")


if __name__ == "__main__":
    main()
