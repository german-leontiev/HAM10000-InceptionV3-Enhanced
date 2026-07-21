# HAM10000: Enhanced InceptionV3 Research Core

[![quality](https://github.com/german-leontiev/HAM10000-InceptionV3-Enhanced/actions/workflows/quality.yml/badge.svg)](https://github.com/german-leontiev/HAM10000-InceptionV3-Enhanced/actions/workflows/quality.yml)

A curated, testable implementation of a seven-class dermoscopic-image
research project. It combines InceptionV3 with channel/spatial attention,
self-conditioned feature modulation and spatial regularization, while making
the evaluation unit explicit: HAM10000 must be split by lesion, not by image.

The repository contains a checkpoint-compatible model definition, deterministic
lesion-grouped manifests, transparent multiclass metrics and an exact paired
McNemar test. It contains no images, checkpoints, credentials or legacy
notebooks.

> Research software only. This project is not a medical device, does not make
> a diagnosis and must not replace examination by a dermatologist,
> dermoscopy or histopathology.

[Русская версия](README.ru.md) · [Live research interface](https://derma.german-leontiev.com)

## What is verified

- The official metadata contains 10,015 images, 7,470 lesions and seven
  diagnostic categories; 1,956 lesions have more than one image.
- Reproduction of the old image-level split finds 1,008 lesions crossing
  partition boundaries, so its performance values are retained only as a
  non-comparable historical record.
- The grouped splitter keeps every `lesion_id` in one partition and preserves
  all 10,015 metadata rows.
- The architecture strictly accepts the archived inference tensors after
  removing the unused legacy auxiliary-head tensors and produces seven logits.
- PyTorch and ONNX production graphs agree on 100/100 deterministic examples;
  the maximum observed probability difference is `1.013279e-06`.

See the [evaluation protocol](docs/evaluation-protocol.md), [model verification
receipt](docs/model-verification.md) and [legacy result audit](docs/legacy-results.md).

## Architecture

```mermaid
flowchart LR
    A[Dermoscopic image] --> B[InceptionV3 stem]
    B --> C[Mixed blocks]
    C --> D[Mixed 6e + CBAM + FiLM]
    D --> E[Mixed 7c + CBAM + FiLM + DropBlock]
    E --> F[Global pooling]
    F --> G[Seven logits]
```

- **CBAM** combines channel and spatial attention.
- **FiLM block** derives channel-wise scale and offset from pooled features.
- **DropBlock** removes contiguous feature regions during training and is a
  no-op during inference.
- The optional Inception auxiliary classifier is correctly resized to seven
  classes when enabled.

## Install and check

The metadata and metric utilities have no third-party runtime dependency:

```bash
python -m pip install -e .
```

Install the model definition explicitly:

```bash
python -m pip install -e '.[model]'
```

Development checks:

```bash
python -m pip install -e '.[dev]'
ruff check .
pytest
```

## Create a leakage-resistant manifest

Download HAM10000 under its own terms and keep the official metadata outside
the repository. Then run:

```bash
ham10000-split HAM10000_metadata.csv \
  --image-directory /path/to/HAM10000_images \
  --output ham10000-split.csv \
  --seed 42
```

The manifest records only split, lesion ID, image ID, diagnosis label and image
path. The command fails on conflicting lesion labels or a class with fewer
than three independent lesions.

## Model construction

```python
from ham10000_inception.model import build_model

model = build_model(num_classes=7)
model.eval()
```

No checkpoint loader is provided. PyTorch checkpoint files may execute code
during deserialization; load only a trusted state dict in a controlled
environment. Public weights and datasets are deliberately outside this repo.

## Research interpretation

The implementation demonstrates an engineering approach to model architecture,
data leakage prevention and reproducible evaluation. A clinical claim would
additionally require an immutable protocol, external cohorts, confidence
intervals, calibration, subgroup analysis and prospective validation.

## References

- P. Tschandl et al., [The HAM10000 dataset](https://doi.org/10.1038/sdata.2018.161), Scientific Data 2018.
- HAM10000 in [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T).
- C. Szegedy et al., [Rethinking the Inception Architecture for Computer Vision](https://doi.org/10.1109/CVPR.2016.308), CVPR 2016.
- S. Woo et al., [CBAM: Convolutional Block Attention Module](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.php), ECCV 2018.

## License and data boundary

Code is available under the [MIT License](LICENSE). This license does not cover
HAM10000/ISIC images, metadata, third-party datasets, checkpoints or pretrained
weights. HAM10000 is distributed separately under non-commercial terms; review
the source dataset license before downloading, using or redistributing it.

