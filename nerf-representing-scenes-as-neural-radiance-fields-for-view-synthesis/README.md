# NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis

This project provides a PyTorch implementation of the Neural Radiance Fields (NeRF) paper, "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis." It aims to reconstruct 3D scenes from a set of 2D images, allowing for novel view synthesis.

## Features

*   **Positional Encodings:** Implementation of positional encoding to help the neural network represent high-frequency details.
*   **Hierarchical Volume Sampling:** (TODO) Use a coarse and fine network to sample intelligently.
*   **Paper's Architecture:** Adherence to the neural network architecture described in the original NeRF paper.
*   **Ray Batching:** (Not from the original paper) Optimized for lower VRAM GPUs through intelligent ray batching, enabling training and inference on a wider range of hardware.

## Installation

This project uses `uv` for dependency management.

1.  **Install `uv` (if you haven't already):**
    ```bash
    pip install uv
    ```

2.  **Install dependencies:**
    ```bash
    uv pip install  matplotlib torch torchinfo
    ```

## Demo
https://github.com/user-attachments/assets/a9859b22-45d8-491d-a96a-9a116cf3669e

