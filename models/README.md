# Checkpoint and label provenance

[dog_breed_model.h5](dog_breed_model.h5) is the original 11,570,016-byte HDF5
checkpoint. It contains the functional graph, trained weights, optimizer state and
training configuration. Git stores the actual file. No separate download, Git LFS,
custom layers or training dataset are needed for inference.

```text
SHA-256  f54acfb5951385a0f33eda30d9b07fbc38fcf63c59ef2f70d20abf4b5a5f6c40
```

From the repository root use `Get-FileHash .\models\dog_breed_model.h5 -Algorithm SHA256`
in PowerShell to check a copy. If it is missing, a new clone contains the original.
The loader verifies this hash, builds the known architecture without downloading
weights and reads only its weights from the checkpoint.

The file records Keras 3.9.2 with the TensorFlow backend and 92 Adam steps.
The original environment listed TensorFlow 2.19.0 and Python 3.11.6. The training
split takes 92 batches per epoch, so the saved step count is consistent with one
epoch. It does not reveal how long training continued or the historical best score.
The restored inference path was exercised with TensorFlow 2.20.0 and Keras 3.11.3.

## Why the label order matters

The original app referenced a missing JSON file and a different model filename.
Both training and CLI code selected the first 20 sorted folders in the Stanford
Dogs image tree. [class_indices.json](class_indices.json) reconstructs that exact
rule from the original folders. It is not a recovered export. The validation run
provides an empirical check on the order. Keep the full folder names, including
synset IDs and internal hyphens.

The Streamlit app and CLI now use the same nearest-neighbor resize as the Keras
training iterator. The original app used Pillow's default resize. Only the CLI
and training iterator had identical resizing before consolidation.

## Historical experiment

A compiled cache from an earlier model builder referenced a frozen ImageNet
ResNet50 with no top, 224 × 224 RGB inputs, global average pooling, a 1,024-unit
ReLU layer and a softmax layer sized from the training directories. It used Adam,
categorical cross-entropy and accuracy. This description comes from static inspection.
No corresponding ResNet50 source file, trained weights or scores were available.
The preserved checkpoint and runnable training path use MobileNetV2.

The ImageNet features are from Keras MobileNetV2. See the
[upstream conversion project](https://github.com/JonathanCMitchell/mobilenet_v2_keras)
and its [notice](THIRD_PARTY_NOTICES.txt). The original project trained the
two dense layers for the selected breeds.
