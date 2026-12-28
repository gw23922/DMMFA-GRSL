# DMMFA

**DMMFA: Directional Mask-Aware Mamba with Multi-Scale Feature Aggregation for Hyperspectral Image Super-Resolution**

## Overview

This repository provides the PyTorch implementation of DMMFA, a deep learning framework for hyperspectral image super-resolution (HSI-SR).

DMMFA integrates Directional Mask-Aware Mamba (DMAM) and Cross-Scale Feature Aggregation (CSFA) to capture spatial dependencies and aggregate multi-scale features for hyperspectral image reconstruction.

## Network Architecture

The proposed network consists of three main components:

- **HSI Branch:** Extracts spectral-spatial features using multiple DMAM blocks with channel attention.
- **MSI Branch:** Extracts spatial features using multiple DMAM blocks with spatial attention.
- **CSFA Module:** Aggregates multi-scale features to reconstruct high-resolution hyperspectral images.

## Requirements

- Python
- PyTorch
- NumPy
- Mamba-SSM

## Usage

Import the network:

```python
from network import DMMFA

model = DMMFA(
    nf=64,
    hsi_bands=31,
    msi_bands=3,
    scale_factor=8
)

output = model(lr_hsi, hr_msi)
```

**Input:**
- `lr_hsi`: Low-resolution hyperspectral image.
- `hr_msi`: High-resolution multispectral image.

**Output:**
- `output`: Reconstructed high-resolution hyperspectral image.

## Citation

If you find this work useful, please consider citing our paper:

```bibtex
@article{DMMFA,
  title={DMMFA: Directional Mask-Aware Mamba with Multi-Scale Feature Aggregation for Hyperspectral Image Super-Resolution},
  author={},
  journal={},
  year={}
}
```

## Acknowledgements

This implementation is built upon PyTorch and Mamba-SSM.