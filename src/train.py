"""Train a new classifier without overwriting the archived checkpoint."""
import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from .model import IMAGES, ROOT, SIZE, build_model, class_names

BATCH_SIZE = 32
EPOCHS = 5


def batches(images, training):
    names = class_names()
    missing = [name for name in names if not (images / name).is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} breed folders in {images}. See data/README.md.")
    augmentation = dict(
        rotation_range=20, zoom_range=0.15, width_shift_range=0.2,
        height_shift_range=0.2, shear_range=0.15, horizontal_flip=True,
        fill_mode="nearest",
    ) if training else {}
    generator = ImageDataGenerator(
        rescale=1.0 / 255, validation_split=0.2, **augmentation
    )
    return generator.flow_from_directory(
        str(images), target_size=SIZE, batch_size=BATCH_SIZE,
        class_mode="categorical", classes=names,
        subset="training" if training else "validation", shuffle=training,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=IMAGES)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "training")
    args = parser.parse_args()
    train = batches(args.images, True)
    validation = batches(args.images, False)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "class_indices.json").write_text(
        json.dumps(train.class_indices, indent=2) + "\n", encoding="utf-8"
    )
    model = build_model(weights="imagenet")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        str(args.output / "dog_breed_model.h5"), save_best_only=True,
        monitor="val_accuracy", mode="max",
    )
    model.fit(train, epochs=EPOCHS, validation_data=validation, callbacks=[checkpoint])


if __name__ == "__main__":
    main()
