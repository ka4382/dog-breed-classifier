# Stanford Dogs

Inference uses the bundled checkpoint and label map. No training images are required.

For evaluation or training, review the [Stanford Dogs dataset page](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html)
and [ImageNet terms](https://image-net.org/download.php) first. Khosla, Jayadevaprakash,
Yao and Li Fei-Fei assembled 20,580 images across 120 breeds from ImageNet.
The images, annotations and sample photos stay outside Git.

From the repository root, run `python scripts/download_dataset.py` to fetch the
793,579,520-byte images archive and extract it. Allow roughly 1.7 GB including
the archive. Add `--annotations` on that first run only if you want bounding boxes.
The classifier uses whole frames. To work offline, place the original archives
in this directory before running the same command. The downloader verifies
[TensorFlow Datasets SHA-256 values](https://github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/stanford_dogs/checksums.tsv)
before extraction and refuses to overwrite an existing image tree.

Expected example path is `data/Images/n02085620-Chihuahua/n02085620_10074.jpg`.
Use `python scripts/explore_dataset.py` for counts or add `--show` for a local preview.

## Which split matters?

The archived training script used Keras directory iterators over `Images`, restricted to
the [20 mapped folders](../models/class_indices.json). For each folder the first
20% of sorted filenames, rounded down, go to validation. The remaining images go
to training. This differs from Stanford's published train/test split.

The optional `python scripts/prepare_data.py` reproduces a separate exploratory
80/20 random-copy workflow with an explicit seed and a fresh output folder.
It copies all 120 breeds. Skip it for this model. The historical train, val and test
folders contained overlapping filenames and cannot serve as independent test sets.
