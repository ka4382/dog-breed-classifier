# Dog Breed Classifier

Identify one of **20 dog breeds** in a photo using a frozen MobileNetV2 and a trained
Keras classification head. Run the model locally from the command line or upload
a photo in Streamlit. The [trained checkpoint](models/README.md) and
[breed order](models/class_indices.json) ship with the repository.

## Validation results

| Metric | Correct predictions | Score |
| --- | ---: | ---: |
| Top-1 accuracy | 576 / 718 | **80.22%** |
| Top-3 accuracy | 682 / 718 | **94.99%** |

These results come from running the saved checkpoint on the reconstructed
validation split. The training script used validation accuracy to select a checkpoint,
so these scores do not establish independent test performance. No original
training curves or per-epoch logs were available.

Breed-level performance varies. The classifier recognized 37 of 39 beagles, but
only 2 of 30 Walker hounds. It labeled 10 Walker hounds as English foxhounds
and 9 as beagles. The [confusion matrix](results/validation_matrix.csv) uses
the [class index order](models/class_indices.json) for both axes, with actual
breeds in rows and predictions in columns.

<details>
<summary>View recall for all 20 breeds</summary>

![Correct predictions and total validation examples per breed](results/validation_recall.svg)

</details>

## Run locally

The commands below use Windows PowerShell and Python 3.11. Use a virtual environment
to keep TensorFlow and protobuf versions separate from other projects.

```powershell
git clone https://github.com/ka4382/dog-breed-classifier.git
Set-Location dog-breed-classifier
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address Streamlit prints and choose a JPEG or PNG. For command-line
inference, replace the path below with a photo you have permission to use.

```powershell
.\.venv\Scripts\python.exe -m src.predict "C:\photos\dog.jpg"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On validation image `n02085620_10074.jpg`, the checkpoint returned
`n02085620-Chihuahua` with a **92.04%** softmax score. This score compares
the 20 supported breeds. It does not measure whether the photo shows a dog or
provide a calibrated probability of correctness.

## How it works

```mermaid
flowchart LR
    A["Photo"] --> B["RGB · 224 × 224 · divide by 255"]
    B --> C["Frozen MobileNetV2"]
    C --> D["Global average pooling"]
    D --> E["128 units · ReLU"]
    E --> F["20 units · softmax"]
    F --> G["Argmax + breed lookup"]
    G --> H["CLI or Streamlit"]
```

The ImageNet backbone produces a 7 × 7 × 1,280 feature map. Pooling averages
each channel before the dense layers. Only **166,548 of 2,424,532 parameters**
are trainable. Inference preserves the original nearest-neighbor resize and
[0, 1] input range. Switching to MobileNetV2's usual [-1, 1] preprocessing would
change the inputs seen by the trained head.

## Training and evaluation

The [Stanford Dogs dataset](https://vision.stanford.edu/aditya86/ImageNetDogs/main.html)
has 120 breeds. The original training script sorted the folder names and took
the first 20, yielding **3,633 images**. Keras reserved the first 20% of each
folder, rounded down, for validation. The training iterator contains 2,915 images
and the validation iterator contains 718. The model uses full images without
bounding-box crops.

| Setting | Original training recipe |
| --- | --- |
| Augmentation | Rotation up to 20°, zoom ±15%, width and height shifts up to 20%, shear range 0.15°, horizontal flips and nearest fill |
| Optimization | Adam with learning rate 0.001 and categorical cross-entropy |
| Schedule | Batch size 32, five epochs configured, shuffled training batches |
| Selection | Keep the best validation accuracy, with no augmentation on validation |

Review [dataset access and split details](data/README.md) first. The download is
only for training or evaluation. From the repository root run the following commands
as needed.

```powershell
.\.venv\Scripts\python.exe scripts\download_dataset.py
.\.venv\Scripts\python.exe scripts\explore_dataset.py
.\.venv\Scripts\python.exe -m src.evaluate --matrix validation.csv
.\.venv\Scripts\python.exe -m src.train --output runs\experiment-01
```

Training can download the Keras ImageNet weights and requires a new output
directory. It writes a separate model and label map there. Inference and evaluation
default to the archived checkpoint. Random augmentation and training order mean
a new run can produce different weights. The five configured epochs do not prove
all five ran.

## Repository guide

| Location | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit photo upload and breed display |
| [src/model.py](src/model.py) and [src/predict.py](src/predict.py) | Network, checksum, image preparation and prediction |
| [src/train.py](src/train.py) and [src/evaluate.py](src/evaluate.py) | Training recipe and validation metrics |
| [models](models/README.md) | Original HDF5 checkpoint, reconstructed labels and provenance |
| [scripts](scripts) and [data](data/README.md) | Verified downloads, exploration and optional alternate split |
| [results](results) and [tests](tests/test_classifier.py) | Validation counts, recall chart and automated checks |

## Limitations and next steps

The model always picks a supported breed, including for mixed breeds, unfamiliar
breeds and non-dog images. A next experiment would reserve a separate test set
before training, measure Walker hound errors on it and evaluate an abstention
threshold. No independent test score is claimed here.

Stanford Dogs was assembled by Khosla, Jayadevaprakash, Yao and Li Fei-Fei using
ImageNet. The backbone uses the [Keras MobileNetV2 implementation](https://keras.io/api/applications/mobilenet/)
of [Sandler et al.](https://arxiv.org/abs/1801.04381). See the existing
[repository license](LICENSE) and [backbone notice](models/THIRD_PARTY_NOTICES.txt).
No dataset photos are distributed.
