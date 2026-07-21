# Security policy

## Supported version

Only the current `main` branch is supported.

## Reporting

Please report a suspected vulnerability privately through GitHub's security
advisory interface. Do not include patient data, credentials or proprietary
model weights in a report.

## Trust boundary

This repository does not download data, deserialize checkpoints or contact
external services at runtime. PyTorch checkpoints use a pickle-based format:
load only trusted files and prefer `torch.load(..., weights_only=True)` in a
controlled environment. Dataset images and model weights are intentionally
excluded from the repository.

