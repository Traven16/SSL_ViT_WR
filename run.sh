#!/bin/bash
# Inference and evaluation for writer retrieval: extract features with a trained checkpoint,
# aggregate them (class token / foreground patch tokens, sum pooling / VLAD) and evaluate.
# Set the four paths below. File names must start with the writer id followed by "-",
# as in the Historical-WI (ICDAR 2017) data, e.g. 1001-IMG_MAX_116403.jpg.
CHECKPOINT=/path/to/checkpoint.pth     # full AttMask checkpoint (the released one works as is)
TRAIN_IMAGES=/path/to/train_binary     # binarized training pages (codebook and PCA are fitted here)
TEST_IMAGES=/path/to/test_binary       # binarized test pages
RUN_DIR=/path/to/output                # features, encodings and results.log are written here

python3 -u main_cmd.py \
    --train=false \
    --force_keypoints=true \
    --extract=true \
    --arch=vit_small \
    --patch_size=16 \
    --extract_train=true \
    --extract_test=true \
    --extract_threshold_foreground=10 \
    --aggregate=true \
    --aggregate_bvlad=false \
    --aggregate_cls=true \
    --aggregate_vlad=true \
    --aggregate_vlad_centroids=100 \
    --retrieval=true \
    --stride_factor_eval=1 \
    --dataset_window_size=224 \
    --checkpoint="$CHECKPOINT" \
    --train_images="$TRAIN_IMAGES" \
    --test_images="$TEST_IMAGES" \
    --dump_run="$RUN_DIR" \
    --incremental_pca_batchsize=0 \
    --model_checkpoint_loadmode=dino \
    --force_single_shot=false \
    --label_authorid_stopchar=-
