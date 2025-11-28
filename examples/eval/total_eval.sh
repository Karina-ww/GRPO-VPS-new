# #!/bin/bash
# set -ex

# set -xeuo pipefail
ray stop --force && ray start --head

export PYTHONPATH="$(pwd):$PYTHONPATH"

BASE_DIR=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo
CKPT_ROOT=${BASE_DIR}/data/checkpoints
DATA_DIR=${BASE_DIR}/datasets/test

# 数据集列表
DATASETS=("amc23" "aime24" "math" "minerva" "olympiad")

# 推理参数
NNODES=1
TP_SIZE=1
N_SAMPLES=4
TEMPERATURE=1
MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=3072

# ========== 遍历所有子目录 ==========
for ckpt_cluster in ${CKPT_ROOT}/*; do
    if [ -d "$ckpt_cluster" ]; then
        echo ">>> Entering cluster: $(basename $ckpt_cluster)"

        # 遍历 global_step_xxx
        for step_dir in ${ckpt_cluster}/global_step_*; do
            if [ -d "$step_dir" ]; then
                step_name=$(basename $step_dir)
                step_num=${step_name##*_}

                # 1. pt -> hf 转换
                HF_MODEL_DIR=${step_dir}/actor/hf_model
                OUTPUT_DIR=${HF_MODEL_DIR}/output_eval
                if [ ! -d "$HF_MODEL_DIR" ]; then
                    echo ">>> Warning: hf_model directory not found at $HF_MODEL_DIR, skipping..."
                    continue  # 跳过当前循环，处理下一个 step_dir
                fi

                # 只处理 220 ~ 250
                if [[ $step_num -ge 220 && $step_num -le 250 ]]; then
                # if [[ $step_num -eq 200  ]]; then
                    echo ">>> Processing $ckpt_cluster/$step_name ..."

                    for dataset in "${DATASETS[@]}"; do
                        DATASET_OUTPUT_PATH="${OUTPUT_DIR}/${dataset}_${step_name}.parquet"
                        
                        # 检查该数据集输出是否已经存在
                        if [ -f "$DATASET_OUTPUT_PATH" ]; then
                            echo ">>> Output for $dataset already exists, skipping..."
                        else
                            echo ">>> Running dataset: $dataset"
                            python -m verl.trainer.main_generation \
                                trainer.nnodes=${NNODES} \
                                trainer.n_gpus_per_node=8 \
                                model.path=${HF_MODEL_DIR} \
                                data.path=${DATA_DIR}/${dataset}.parquet \
                                data.output_path=${DATASET_OUTPUT_PATH} \
                                data.batch_size=2048 \
                                data.n_samples=${N_SAMPLES} \
                                rollout.name=vllm \
                                rollout.gpu_memory_utilization=0.9 \
                                rollout.enforce_eager=False \
                                rollout.free_cache_engine=False \
                                rollout.tensor_model_parallel_size=${TP_SIZE} \
                                rollout.temperature=${TEMPERATURE} \
                                rollout.top_k=-1 \
                                rollout.top_p=1.0 \
                                rollout.prompt_length=${MAX_PROMPT_LENGTH} \
                                rollout.response_length=${MAX_RESPONSE_LENGTH} \
                                rollout.max_num_batched_tokens=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
                        fi
                    done
                fi
            fi
        done
    fi
done
