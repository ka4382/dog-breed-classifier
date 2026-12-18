"""Download and verify Stanford Dogs archives on explicit request."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

DATA = Path(__file__).resolve().parents[1] / "data"
URL = "https://vision.stanford.edu/aditya86/ImageNetDogs/"
ARCHIVES = {
    "images.tar": ("Images", "a443fc2f9a851aa1a7b8e4fa4af94b8459fce2c9f5a2f4dd4669cf9673a4ec58"),
    "annotation.tar": ("Annotation", "662ed36f707be6b195c2fda392d8e153e83af28cedc8e2134a649f198def30fd"),
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Checksum failed for {path}. Check the archive source.")


def download_and_extract(name, directory):
    folder, digest = ARCHIVES[name]
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / folder).exists():
        raise FileExistsError(f"{folder} exists. Choose a fresh --data directory.")
    path = directory / name
    if not path.exists():
        print(f"Downloading {name} ...")
        partial = path.with_suffix(".tar.part")
        with urlopen(URL + name, timeout=60) as source, partial.open("xb") as target:
            shutil.copyfileobj(source, target)
        verify(partial, digest)
        partial.rename(path)
    verify(path, digest)
    with tarfile.open(path, "r:") as archive:
        for item in archive:
            parts = Path(item.name).parts
            if not parts or parts[0] != folder or ".." in parts:
                raise ValueError(f"Unexpected archive entry {item.name}")
            if item.isdir():
                continue
            if not item.isfile() or len(parts) != 3:
                raise ValueError(f"Unexpected archive member {item.name}")
            target = directory.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(item) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    print(f"Extracted {folder} into {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--annotations", action="store_true", help="Also fetch bounding boxes")
    args = parser.parse_args()
    download_and_extract("images.tar", args.data)
    if args.annotations:
        download_and_extract("annotation.tar", args.data)
