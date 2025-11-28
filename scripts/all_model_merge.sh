#!/bin/bash
set -ex

# ========== 环境变量 ==========
export PYTHONPATH="$(pwd):$PYTHONPATH"

BASE_DIR=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo
# CKPT_ROOT=${BASE_DIR}/data/checkpoints
DATA_DIR=${BASE_DIR}/datasets/test

CKPT_ROOT=('/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/data/checkpoints/step-7B-top10-cluster-k2')
# ========== 遍历所有子目录 ==========
for ckpt_cluster in ${CKPT_ROOT}/*; do
    if [ -d "$ckpt_cluster" ]; then
        echo ">>> Entering cluster: $(basename $ckpt_cluster)"

        # 遍历 global_step_xxx
        for step_dir in ${ckpt_cluster}/global_step_*; do
            if [ -d "$step_dir" ]; then
                step_name=$(basename $step_dir)
                step_num=${step_name##*_}

                # 只处理 200 ~ 250
                if [[ $step_num -ge 220 && $step_num -le 250 ]]; then
                    echo ">>> Processing $ckpt_cluster/$step_name ..."

                    # 1. pt -> hf 转换
                    HF_MODEL_DIR=${step_dir}/actor/hf_model
                    if [ ! -d "$HF_MODEL_DIR" ]; then
                        python -m scripts.model_merge \
                            --local_dir ${step_dir}/actor \
                            --target_dir ${HF_MODEL_DIR}
                    else
                        echo "HF model already exists: $HF_MODEL_DIR"
                    fi

              
                fi
            fi
        done
    fi
done
