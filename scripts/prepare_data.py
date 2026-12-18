"""Optional random 80/20 directory split. The archived model did not use this split."""
import argparse
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parents[1]


def split_data(images, output, seed):
    rng = random.Random(seed)
    breeds = sorted(p for p in images.iterdir() if p.is_dir())
    output.mkdir(parents=True, exist_ok=False)
    for folder in breeds:
        files = sorted(folder.glob("*.jpg"))
        rng.shuffle(files)
        cut = int(len(files) * 0.8)
        for split, subset in (("train", files[:cut]), ("val", files[cut:])):
            target = output / split / folder.name
            target.mkdir(parents=True)
            for image in subset:
                shutil.copyfile(image, target / image.name)
        print(f"{folder.name}  {cut} train, {len(files)-cut} validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=ROOT / "data" / "Images")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "random-split")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    split_data(args.images, args.output, args.seed)
