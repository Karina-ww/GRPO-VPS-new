# model_path=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/data/checkpoints/step-1B-top10-cluster-k4/global_step_250/actor
# export PYTHONPATH="$PYTHONPATH:$(pwd)"
# python -m scripts.model_merge \
#     --local_dir ${model_path} \
#     --target_dir ${model_path}/hf_model

#!/bin/bash

# 1. 定义基础路径
BASE_MODEL_PATH="/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/data/checkpoints/step-1B-top10-cluster-k4"

# 2. 将当前目录加入 PYTHONPATH (这部分在循环外执行一次即可)
export PYTHONPATH="$PYTHONPATH:$(pwd)"

# 3. 使用 for 循环遍历三个 step
for step in 230 240 250; do
  echo "正在处理 step: $step..."

  # 4. 拼接完整的源路径和目标路径
  local_dir="${BASE_MODEL_PATH}/global_step_${step}/actor"
  target_dir="${local_dir}/hf_model"

  # 5. 执行你的 Python 命令
  python -m scripts.model_merge \
    --local_dir "${local_dir}" \
    --target_dir "${target_dir}"

  echo "step: $step 处理完成。"
  echo "----------------------------------------"
done

echo "所有 step 处理完毕！"