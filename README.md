# Self-Supervised Vision Transformers for Writer Retrieval

This repository contains the code implementation of the paper:

**Self-Supervised Vision Transformers for Writer Retrieval**  
Tim Raven, Arthur Matei, Gernot A. Fink  
Published at ICDAR 2024

The method proposed in this paper achieves state-of-the-art performance on the **Historical-WI dataset** and the **HisIR19 dataset** for the task of writer retrieval.

[Read the paper on arXiv](https://arxiv.org/abs/2409.00751)

![Overview Schematic](assets/FIg1.drawio_6-1.png)

## Overview

In this work, we present a novel self-supervised learning approach using Vision Transformers for the task of writer retrieval. Our method leverages an attention-based masking strategy (AttMask) to effectively learn representations from handwritten text images without requiring any labeled data. By fine-tuning the self-supervised models, we are able to outperform existing state-of-the-art methods on key writer identification benchmarks.

Key Contributions:
- Self-supervised Vision Transformers tailored for writer retrieval.
- Application of the AttMask technique for efficient representation learning.
- Benchmarking results showing state-of-the-art performance on historical handwriting datasets.

## Requirements

Python 3.10 or newer with `torch`, `torchvision`, `timm`, `kornia`, `tensorboard`, `scikit-learn`, `scikit-image`, `opencv-python`, `joblib`, `tqdm`, `pandas` and `Pillow`. Feature extraction uses a GPU if one is available and otherwise runs on the CPU.

The input images are expected to be binarized, and each file name must start with the writer id followed by `-` (as in the Historical-WI data, e.g. `1001-IMG_MAX_116403.jpg`).

## Training

Our method builds on top of the AttMask framework, with only a few adjustments. The necessary code and modifications are included in the `attmask` folder.

The training script is `attmask/run.sh` (run it from inside the `attmask` folder). It shows the settings used for the paper's model; set the data and output paths at its top.

### Notes:
- We made slight changes to the default values in the AttMask code, particularly related to the location of training data. Ensure you update paths and parameters according to your setup.
- The training data paths and parameters should be updated according to your own dataset location.

## Inference

For inference, we provide an example script located in the root folder as `run.sh`. This script demonstrates how to apply the trained model for writer retrieval on unseen data. Set the checkpoint, the training and test image folders and an output folder at its top. Codebook and PCA are fitted on the training folder; the results are printed and written to `results.log` in the output folder.

**Important:** This script is different from the training script found in the `attmask` folder.

## Disclaimer

Please note that while the code includes various functionalities, not all of them are required for reproducing our results. These features are part of the broader implementation and may not work out-of-the-box for other use cases. We recommend reviewing and testing them individually based on your specific needs.
