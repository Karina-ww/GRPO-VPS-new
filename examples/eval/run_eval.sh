# #!/bin/bash
# set -ex

# # ========== 环境变量 ==========
# export PYTHONPATH="$(pwd):$PYTHONPATH"

# BASE_DIR=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo
# CKPT_ROOT=${BASE_DIR}/data/checkpoints
# DATA_DIR=${BASE_DIR}/datasets/test

# # 数据集列表
# DATASETS=("amc23" "aime2025" "math")

# # 推理参数
# NNODES=1
# TP_SIZE=1
# N_SAMPLES=4
# TEMPERATURE=0.9
# MAX_PROMPT_LENGTH=1024
# MAX_RESPONSE_LENGTH=3072

# # ========== 只处理指定模型目录 ==========
# ckpt_cluster="${CKPT_ROOT}/step-QwenMath7B-cluster"  # 直接指定目标模型目录
# if [ -d "$ckpt_cluster" ]; then
#     echo ">>> Entering cluster: $(basename $ckpt_cluster)"

#     # 遍历该目录下的 global_step_xxx
#     for step_dir in ${ckpt_cluster}/global_step_*; do
#         if [ -d "$step_dir" ]; then
#             step_name=$(basename $step_dir)
#             step_num=${step_name##*_}

#             # 只处理 step_num=200（保持原逻辑）
#             if [[ $step_num -eq 250  ]]; then
#                 echo ">>> Processing $ckpt_cluster/$step_name ..."

#                 # 1. pt -> hf 转换（如果已有转换好的hf_model可跳过）
#                 HF_MODEL_DIR=${step_dir}/actor/hf_model
#                 OUTPUT_DIR=${HF_MODEL_DIR}/output_eval_09

#                 for dataset in "${DATASETS[@]}"; do
#                     DATASET_OUTPUT_PATH="${OUTPUT_DIR}/${dataset}_${step_name}.parquet"
                    
#                     # 检查输出是否已存在，避免重复运行
#                     if [ -f "$DATASET_OUTPUT_PATH" ]; then
#                         echo ">>> Output for $dataset already exists, skipping..."
#                     else
#                         echo ">>> Running dataset: $dataset"
#                         python -m verl.trainer.main_generation \
#                             trainer.nnodes=${NNODES} \
#                             trainer.n_gpus_per_node=8 \
#                             model.path=${HF_MODEL_DIR} \
#                             data.path=${DATA_DIR}/${dataset}.parquet \
#                             data.output_path=${DATASET_OUTPUT_PATH} \
#                             data.batch_size=2048 \
#                             data.n_samples=${N_SAMPLES} \
#                             rollout.name=vllm \
#                             rollout.gpu_memory_utilization=0.9 \
#                             rollout.enforce_eager=False \
#                             rollout.free_cache_engine=False \
#                             rollout.tensor_model_parallel_size=${TP_SIZE} \
#                             rollout.temperature=${TEMPERATURE} \
#                             rollout.top_k=-1 \
#                             rollout.top_p=1.0 \
#                             rollout.prompt_length=${MAX_PROMPT_LENGTH} \
#                             rollout.response_length=${MAX_RESPONSE_LENGTH} \
#                             rollout.max_num_batched_tokens=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
#                     fi
#                 done
#             fi
#         fi
#     done
# fi

#!/bin/bash
set -ex

# ========== 环境变量 ==========
export PYTHONPATH="$(pwd):$PYTHONPATH"

BASE_DIR=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo
CKPT_ROOT=${BASE_DIR}/data/checkpoints
DATA_DIR=${BASE_DIR}/datasets/test

# 数据集列表
DATASETS=("amc23" "aime2025")

# 推理参数
NNODES=1
TP_SIZE=1
N_SAMPLES=4
TEMPERATURES=("0.6" "0.7" "0.8" "1.1")  # 温度值列表
MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=3072

# ========== 处理指定模型目录 ==========
ckpt_cluster="${CKPT_ROOT}/step-QwenMath7B-cluster"
if [ -d "$ckpt_cluster" ]; then
    echo ">>> Entering cluster: $(basename $ckpt_cluster)"

    for step_dir in ${ckpt_cluster}/global_step_*; do
        if [ -d "$step_dir" ]; then
            step_name=$(basename $step_dir)
            step_num=${step_name##*_}

            if [[ $step_num -eq 230  ]]; then
                echo ">>> Processing $ckpt_cluster/$step_name ..."
                HF_MODEL_DIR=${step_dir}/actor/hf_model

                # 遍历温度值
                for temp in "${TEMPERATURES[@]}"; do
                    echo ">>> Starting temperature: $temp"
                    # 用sed去除小数点（替换.为空）
                    temp_suffix=$(echo ${temp} | sed 's/\.//g')
                    OUTPUT_DIR="${HF_MODEL_DIR}/output_eval_${temp_suffix}"

                    for dataset in "${DATASETS[@]}"; do
                        DATASET_OUTPUT_PATH="${OUTPUT_DIR}/${dataset}_${step_name}_temp${temp}.parquet"
                        
                        if [ -f "$DATASET_OUTPUT_PATH" ]; then
                            echo ">>> Output for $dataset (temp $temp) already exists, skipping..."
                        else
                            echo ">>> Running dataset: $dataset with temperature $temp"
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
                                rollout.temperature=${temp} \
                                rollout.top_k=-1 \
                                rollout.top_p=1.0 \
                                rollout.prompt_length=${MAX_PROMPT_LENGTH} \
                                rollout.response_length=${MAX_RESPONSE_LENGTH} \
                                rollout.max_num_batched_tokens=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
                        fi
                    done
                done
            fi
        fi
    done
fi