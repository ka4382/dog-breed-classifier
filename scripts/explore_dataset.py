"""Count all images and optionally display five random breeds."""
import argparse
from pathlib import Path
import random

IMAGES = Path(__file__).resolve().parents[1] / "data" / "Images"


def explore(images, show):
    folders = {folder: sorted(folder.glob("*.jpg")) for folder in sorted(images.iterdir())
               if folder.is_dir()}
    print(f"{len(folders)} breeds, {sum(map(len, folders.values()))} JPEGs")
    if show:
        import matplotlib.pyplot as plt

        sample = random.sample(list(folders), min(5, len(folders)))
        fig, axes = plt.subplots(1, len(sample), figsize=(15, 5), squeeze=False)
        for axis, folder in zip(axes[0], sample):
            axis.imshow(plt.imread(random.choice(folders[folder])))
            axis.set_title(folder.name.partition("-")[2].replace("_", " "))
            axis.axis("off")
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    explore(args.images, args.show)
