#!/bin/bash

#SBATCH --partition=q-ywxzml3j      # 你的分区名
#SBATCH --job-name=FM-DeepDriver-base
#SBATCH --nodes=1                   # 我们先假设在单节点上运行
#SBATCH --ntasks-per-node=1         # 这个任务脚本本身作为一个任务
#SBATCH --gres=gpu:8                # 请求8个GPU，对应你脚本里的 GPUS_PER_NODE=8
#SBATCH --cpus-per-task=224          # 为这个任务分配80个CPU核心 (例如每个GPU 10个)
#SBATCH --time=2:00:00           # 运行时间限制
#SBATCH --output=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/logs/eval_basemodel-%j.out  # 将标准输出和错误重定向到文件，%j是作业ID
# --- 任务执行区 ---

# 打印任务信息
echo "Starting job ${SLURM_JOB_ID} on host $(hostname)"
echo "Job allocated on partition ${SLURM_JOB_PARTITION}"
echo "Job allocated on node(s): ${SLURM_JOB_NODELIST}"
echo "Using ${SLURM_GPUS_ON_NODE} GPUs"


module load cuda12.1/toolkit/12.1.1

# 激活你的Python虚拟环境 (如果需要的话)
source /home/ywxzml3j/ywxzml3juser28/workspace/step/step_env/bin/activate

# 执行你原来的bash脚本
bash /home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/scripts/model_merge.sh
bash /home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/examples/eval/base.sh

echo "Job finished with exit code $?"