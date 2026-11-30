#!/bin/bash
# Self-supervised pre-training (AttMask) as used for the paper's model: ViT-S/16, 256-px windows
# with 87.5 % overlap from the binarized training pages, morphological augmentation, AttMask-High
# masking, 20 epochs. Run from inside this folder: cd attmask && bash run.sh
DATA=/path/to/train_binary        # binarized training pages, file names "<writer id>-<...>"
OUT=/path/to/experiments          # logs and checkpoints

python3 -u main_attmask.py \
    --data_path="$DATA" \
    --output_dir="$OUT" \
    --arch=vit_small \
    --patch_size=16 \
    --augmentation=morph \
    --pred_shape=attmask_high \
    --window_size=256 \
    --overlap=0.875 \
    --at_least_white=0 \
    --batch_size_per_gpu=128 \
    --epochs=20 \
    --warmup_epochs=2 \
    --freeze_last_layer=1 \
    --num_workers=24
