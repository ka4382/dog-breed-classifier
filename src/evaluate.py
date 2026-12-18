"""Evaluate the archived checkpoint on the reconstructed validation subset."""
import argparse
from pathlib import Path

import numpy as np

from .model import IMAGES, N_CLASSES, class_names, load_classifier
from .train import batches


def evaluate(images):
    data = batches(images, False)
    model = load_classifier()
    matrix = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    top3 = 0
    for i in range(len(data)):
        x, y = data[i]
        scores = model(x, training=False).numpy()
        labels = y.argmax(axis=1)
        np.add.at(matrix, (labels, scores.argmax(axis=1)), 1)
        top3 += (scores.argsort(axis=1)[:, -3:] == labels[:, None]).any(axis=1).sum()
        if i == 0:
            print("First validation example:", data.filenames[0],
                  class_names()[scores[0].argmax()], float(scores[0].max()))
    print(f"Validation top-1: {matrix.trace()}/{data.samples} ({matrix.trace()/data.samples:.2%})")
    print(f"Validation top-3: {top3}/{data.samples} ({top3/data.samples:.2%})")
    return matrix


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--matrix", type=Path, help="Optional output CSV in class index order")
    args = parser.parse_args()
    counts = evaluate(args.images)
    if args.matrix:
        np.savetxt(args.matrix, counts, delimiter=",", fmt="%d")
