#!/bin/bash
set -xeuo pipefail
ray stop --force && ray start --head --include-dashboard=True  --object-store-memory=53687091200
# ------------------------------------- Device and Env Settings -------------------------------------
# export CUDA_VISIBLE_DEVICES=4,5,6,7
export GPUS_PER_NODE=8
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export HYDRA_FULL_ERROR=1
export RAY_LOGGING_LEVEL=DEBUG
export SWANLAB_API_KEY=yhi3xknn95gSG0YNc7d84

# ------------------------------------- Experiment Parameters -------------------------------------
project_name="stepReward"
exp_name="step-1B-top10-cluster-woGRPO"
step_rule="top10" # top20 / uniform

MODEL_PATH="/home/ywxzml3j/ywxzml3juser28/workspace/models/Qwen2.5-Math-1.5B"
TRAIN_FILES=/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/datasets/decomposed/math/train.parquet
VAL_DIR=${VAL_DIR:-"./datasets/test"}
VAL_FILES=['/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/datasets/decomposed/math/test.parquet','/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/datasets/decomposed/amc23/test.parquet','/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/datasets/decomposed/aime2025/test.parquet']

loss_mode=vanilla

# rollout config
rollout_engine="vllm"
n_resp_per_prompt=8
gpu_memory_utilization=0.8
gen_tp=1
use_dynamic_bsz=true

# RL PPO params
train_batch_size=512
ppo_mini_batch_size=128
ppo_micro_batch_size_per_gpu=8
max_prompt_length=1024
max_response_length=3072
actor_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 2))
infer_ppo_max_token_len=$(((max_prompt_length + max_response_length) * 3))

clip_ratio_low=0.2
clip_ratio_high=0.27
kl_coef=0.0
kl_loss_coef=0.0
use_kl_loss=false
use_kl_in_reward=true
reward_manager="naive"
adv_estimator="step_only"
shuffle_dataset=true

# training config
total_epochs=20
val_before_train=True
save_freq=10
test_freq=5
NNODES=${VERL_N_TRAIN_NODE:-1}
sp_size=1
temperature=1.0
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
val_top_p=0.7


# ------------------------------------- Logging & Directory Setup -------------------------------------
LOCAL_DIR="data/checkpoints/${exp_name}"
mkdir -p "${LOCAL_DIR}"

VAL_SAVE_RESULTS_DIR="data/logs/test_generations_${exp_name}"
mkdir -p "${VAL_SAVE_RESULTS_DIR}"

TENSORBOARD_DIR="./tensorboard"
mkdir -p "${TENSORBOARD_DIR}"

WANDB_DIR="./wandb"
mkdir -p "${WANDB_DIR}"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=${adv_estimator} \
    +actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.train_batch_size=${train_batch_size} \
    data.shuffle=${shuffle_dataset} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    +data.accuracy_lower_bound=0 \
    +data.accuracy_upper_bound=1000000 \
    +data.std_filter_beta=0.5 \
    +data.filter_cache_regenerate=true \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu} \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.kl_loss_type="low_var_kl" \
    +actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    +actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.name=${rollout_engine} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization} \
    actor_rollout_ref.rollout.enable_chunked_prefill=true \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((max_prompt_length + max_response_length)) \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${sp_size} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    +algorithm.use_step_prob_reward=true \
    +algorithm.step_prob_reward_k=3 \
    +algorithm.step_rule="${step_rule}" \
    +algorithm.step_prob_reward_min_gap=50 \
    +algorithm.step_prob_reward_assign_mode=segment_last_token \
    trainer.logger='["console","swanlab"]' \
    trainer.project_name="${project_name}" \
    trainer.experiment_name="${exp_name}" \
    trainer.n_gpus_per_node="${GPUS_PER_NODE}" \
    trainer.nnodes="${NNODES}" \
    +trainer.val_before_train=${val_before_train} \
    trainer.test_freq=${test_freq} \
    trainer.save_freq=${save_freq} \
    trainer.total_epochs=${total_epochs} \
    +trainer.val_save_results_dir=${VAL_SAVE_RESULTS_DIR} \
    trainer.default_local_dir="${LOCAL_DIR}" \
    reward_model.reward_manager=${reward_manager} \
    +reward_model.reward_manager_shaping_function_name="threshold_0" \
    +reward_model.compute_score_name="mean_exp_log_softmax" \
    +reward_model.repetition_penalty=true \
    +reward_model.val_reward_manager=${reward_manager} \
    +reward_model.format_mode="Qwen" \
    "$@"
    
ray stop