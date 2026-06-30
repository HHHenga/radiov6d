#!/bin/bash
# Evaluate all checkpoints from epoch 0 to 19 on BOTH NOCS and TOYL
# Results go to exp_data/dev10/results/{nocs,toyl}/epochXXXX/

set -x

EXP_DIR="exp_data/dev10"
START=0
END=19

for epoch in $(seq $START $END); do
    EPOCH_STR=$(printf "%04d" $epoch)
    CKPT="${EXP_DIR}/models/epoch=${EPOCH_STR}.ckpt"
    
    echo "=== Epoch $epoch ==="

    NOCS_DIR="${EXP_DIR}/results/nocs/epoch${EPOCH_STR}"
    TOYL_DIR="${EXP_DIR}/results/toyl/epoch${EPOCH_STR}"
    mkdir -p "$NOCS_DIR" "$TOYL_DIR"
    mkdir -p "$NOCS_DIR/viz" "$NOCS_DIR/pcds" "$TOYL_DIR/viz" "$TOYL_DIR/pcds"

    # Quote ckpt path to prevent Hydra from parsing '=' in filename
    CUDA_VISIBLE_DEVICES=0 /opt/conda/envs/oryon/bin/python run_test.py \
        -cp "$EXP_DIR/" \
        "eval.ckpt='${CKPT}'" \
        dataset.test.name=nocs \
        test.mask=predicted \
        "tmp.results_out='${NOCS_DIR}'" &
    PID_NOCS=$!

    CUDA_VISIBLE_DEVICES=0 /opt/conda/envs/oryon/bin/python run_test.py \
        -cp "$EXP_DIR/" \
        "eval.ckpt='${CKPT}'" \
        dataset.test.name=toyl \
        test.mask=predicted \
        "tmp.results_out='${TOYL_DIR}'" &
    PID_TOYL=$!

    wait $PID_NOCS $PID_TOYL
    echo "=== Epoch $epoch done ==="
done

echo "All evaluations complete."
