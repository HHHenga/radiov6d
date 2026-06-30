#!/bin/bash
# Evaluate dev10 checkpoints epoch 0000-0009 on NOCS cross_scene_val
set -x

EXP_NAME=dev10
EXP_DIR=exp_data/${EXP_NAME}
OUT_DIR=${EXP_DIR}_val
CKPT_DIR=${EXP_DIR}/models

mkdir -p "${OUT_DIR}"

for EP in $(seq -w 0 9); do
    EPOCH_STR=$(printf "%04d" $EP)
    CKPT="${CKPT_DIR}/epoch=${EPOCH_STR}.ckpt"
    EPOCH_OUT="${OUT_DIR}/eval_${EP}"
    mkdir -p "${EPOCH_OUT}"
    mkdir -p "${EPOCH_OUT}/viz"

    echo "============================================"
    echo "Evaluating ${CKPT} on nocs/cross_scene_val..."
    echo "============================================"

    CUDA_VISIBLE_DEVICES=0 python run_test.py \
        -cp "${EXP_DIR}/" \
        "eval.ckpt='${CKPT}'" \
        dataset.test.name=nocs \
        dataset.test.split=cross_scene_val \
        test.mask=predicted \
        "tmp.results_out='${EPOCH_OUT}'" \
        2>&1 | tee "${EPOCH_OUT}/log.txt"

    echo ""
done

echo "All evaluations complete."
echo "Results in: ${OUT_DIR}/"
