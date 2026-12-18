"""Rebuild the original network and load the verified checkpoint weights."""
import hashlib
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "data" / "Images"
CHECKPOINT = ROOT / "models" / "dog_breed_model.h5"
INDICES = ROOT / "models" / "class_indices.json"
SHA256 = "f54acfb5951385a0f33eda30d9b07fbc38fcf63c59ef2f70d20abf4b5a5f6c40"
SIZE = (224, 224)
N_CLASSES = 20


def class_names():
    mapping = json.loads(INDICES.read_text(encoding="utf-8"))
    names = sorted(mapping)
    if len(names) != N_CLASSES or mapping != dict(zip(names, range(N_CLASSES))):
        raise ValueError("Expected the 20 training folders in sorted index order.")
    return names


def build_model(weights=None):
    base = tf.keras.applications.MobileNetV2(
        weights=weights, include_top=False, input_shape=(*SIZE, 3)
    )
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(N_CLASSES, activation="softmax")(x)
    return tf.keras.Model(base.input, outputs)


def load_classifier():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Restore {CHECKPOINT.name} from Git before predicting.")
    with CHECKPOINT.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected checkpoint. Restore the original model from Git.")
    model = build_model()
    model.load_weights(CHECKPOINT)
    if model.output_shape[-1] != len(class_names()):
        raise ValueError("The model and label map have different class counts.")
    return model
