#!/bin/bash

set -ex
ray stop --force && ray start --head 

# ========== 环境变量 ==========
export PYTHONPATH="$(pwd):$PYTHONPATH"

# 基础工作目录
BASE_DIR=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo
DATA_DIR=${BASE_DIR}/datasets/test

# **修改点1: 定义四个基础模型的路径数组**
BASE_MODELS=(
    "/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/data/checkpoints/step-1B-top10-cluster-k4/global_step_230/actor/hf_model"
    "/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/data/checkpoints/step-1B-top10-cluster-k4/global_step_240/actor/hf_model"
    "/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/data/checkpoints/step-1B-top10-cluster-k4/global_step_250/actor/hf_model"

)

# 数据集列表
DATASETS=("amc23" "aime24" "math" "olympiad")

# 推理参数
NNODES=1
TP_SIZE=1
N_SAMPLES=4
TEMPERATURE=1
MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=3072

# ========== 遍历所有指定的基础模型 ==========
# **修改点2: 循环逻辑改为遍历模型路径数组**
for model_path in "${BASE_MODELS[@]}"; do
    if [ -d "$model_path" ]; then
        model_name=$(basename "$model_path")
        echo ">>> [START] Processing base model: $model_name"

        # 定义每个模型的输出根目录
        MODEL_OUTPUT_ROOT="${model_path}/eval_output"
        mkdir -p "${MODEL_OUTPUT_ROOT}"

        # 遍历数据集进行评估
        for dataset in "${DATASETS[@]}"; do
            # **修改点3: 构建输出文件名，包含模型名和数据集名**
            output_filename="${model_name}_${dataset}.parquet"
            DATASET_OUTPUT_PATH="${MODEL_OUTPUT_ROOT}/${output_filename}"
            
            # 检查该数据集输出是否已经存在
            if [ -f "$DATASET_OUTPUT_PATH" ]; then
                echo ">>> Output for dataset '$dataset' already exists at '${DATASET_OUTPUT_PATH}', skipping..."
            else
                echo ">>> Running evaluation for dataset: $dataset"
                python -m verl.trainer.main_generation \
                    trainer.nnodes=${NNODES} \
                    trainer.n_gpus_per_node=8 \
                    model.path=${model_path} \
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
        echo ">>> [END] Finished processing base model: $model_name"
        echo "--------------------------------------------------"
    else
        echo ">>> Warning: Model directory not found at '$model_path', skipping..."
    fi
done

echo "All evaluations completed."