set -x
# export CUDA_VISIBLE_DEVICES=0,1,2,3
# export CUDA_VISIBLE_DEVICES=4,5,6,7

export PYTHONPATH=`pwd`:$PYTHONPATH

nnodes=1
tp_size=1

# Vllm
n_samples=8
temperature=1
max_prompt_length=1024
max_response_length=3072

# Path
base_dir=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo
model_path=${base_dir}/data/checkpoints/DrGRPO-qwenMath-1B-cluster/global_step_220/actor/hf_model
output_dir=${model_path}/output_eval
# data_dir=${base_dir}/data/test
data_dir=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/datasets/test
dataset=aime24

python -m verl.trainer.main_generation \
    trainer.nnodes=${nnodes} \
    trainer.n_gpus_per_node=8 \
    model.path=${model_path} \
    data.path=${data_dir}/${dataset}.parquet \
    data.output_path=${output_dir}/${dataset}.parquet \
    data.batch_size=512 \
    data.n_samples=${n_samples} \
    rollout.name=vllm \
    rollout.gpu_memory_utilization=0.9 \
    rollout.enforce_eager=False \
    rollout.free_cache_engine=False \
    rollout.tensor_model_parallel_size=${tp_size} \
    rollout.temperature=$temperature \
    rollout.top_k=-1 \
    rollout.top_p=1.0 \
    rollout.prompt_length=$max_prompt_length \
    rollout.response_length=$max_response_length \
    rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length))
