# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import os
import uuid
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Type, Dict, List
from omegaconf import ListConfig
import numpy as np
import pandas as pd
import ray
import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, RandomSampler, SequentialSampler
from tqdm import tqdm
import time
import copy
import json
import torch.nn.functional as F
from typing import Optional
from verl.utils.model import compute_position_id_with_mask
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
    reduce_metrics,
)
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger

WorkerType = Type[Worker]


class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """

    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """

    GAE = "gae"
    GAE_STEP = "gae_step"
    GRPO = "grpo"
    REINFORCE_PLUS_PLUS = "reinforce_plus_plus"
    REINFORCE_PLUS_PLUS_BASELINE = "reinforce_plus_plus_baseline"
    REMAX = "remax"
    RLOO = "rloo"
    OPO = "opo"
    GPO = "gpo"
    GRPO_STEP = "grpo_step"
    DrGRPO = "drgrpo"
    STEP_only = "step_only"
    PPO_STEP = "ppo_step"


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    Mapping
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes, use_gpu=True, max_colocate_count=1, name_prefix=resource_pool_name
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum([n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes])

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray.state.available_resources_per_node()
        node_available_gpus = {node: node_info.get("GPU", 0) for node, node_info in node_available_resources.items()}

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = sum(
            [n_gpus for process_on_nodes in self.resource_pool_spec.values() for n_gpus in process_on_nodes]
        )
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )

        # check each resource pool can be satisfied, O(#resource_pools * #nodes)
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            num_gpus, num_nodes = process_on_nodes[0], len(process_on_nodes)
            for node, available_gpus in node_available_gpus.items():
                if available_gpus >= num_gpus:
                    node_available_gpus[node] -= num_gpus
                    num_nodes -= 1
                    if num_nodes == 0:
                        break
            if num_nodes > 0:
                raise ValueError(
                    f"Resource pool {resource_pool_name}: {num_gpus}*{num_nodes}"
                    + "cannot be satisfied in this ray cluster"
                )


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]
    attention_mask = data.batch["attention_mask"]
    response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=0.95, num_repeat=1, norm_adv_by_std_in_grpo=True, actor_rollout_wg=None, count_down=None):
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            eos_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GAE_STEP:
        advantages, returns = core_algos.compute_gae_step_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            eos_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            eos_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.DrGRPO:
        advantages, returns = core_algos.compute_grpo_nostd_outcome_advantage_old(
            token_level_rewards=data.batch["token_level_rewards"],
            eos_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.GRPO_STEP:
        advantages, returns = core_algos.compute_grpo_nostd_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            eos_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            values=data.batch["values"]
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.PPO_STEP:
        # breakpoint()
        advantages, returns = core_algos.compute_ppo_step_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            eos_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            values=data.batch["values"],
            # cut_counts=count_down
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.STEP_only:
        data.batch["advantages"] = data.batch["values"]
        data.batch["returns"] = data.batch["values"]
        
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE:
        advantages, returns = core_algos.compute_reinforce_plus_plus_baseline_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            eos_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            eos_mask=data.batch["response_mask"],
            gamma=gamma,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        advantages, returns = core_algos.compute_remax_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            reward_baselines=data.batch["reward_baselines"],
            eos_mask=data.batch["response_mask"],
        )

        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        advantages, returns = core_algos.compute_rloo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    elif adv_estimator == AdvantageEstimator.OPO:
        advantages, returns = core_algos.compute_opo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            eos_mask=data.batch["response_mask"],
            index=data.non_tensor_batch["uid"],
            value_baseline="optimal"      
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        raise NotImplementedError
    return data


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    if name not in timing_raw:
        timing_raw[name] = 0
    timing_raw[name] += timer.last


class RayPPOTrainer:
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        reward_fn=None,
        val_reward_fn=None,
    ):
        # assert torch.cuda.is_available(), 'cuda must be available on driver'

        self.tokenizer = tokenizer
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls
        self.validation_generations_logger = ValidationGenerationsLogger()

        # define in-reward KL control
        # kl loss control currently not suppoorted
        # if not self.config.actor_rollout_ref.actor.get('use_kl_loss', False):
        #     self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)
        if self.use_reference_policy:
            if config.algorithm.kl_ctrl.type == 'fixed':
                self.kl_ctrl = core_algos.FixedKLController(kl_coef=config.algorithm.kl_ctrl.kl_coef)
            elif config.algorithm.kl_ctrl.type == 'adaptive':
                assert config.algorithm.kl_ctrl.horizon > 0, f'horizon must be larger than 0. Got {config.critic.kl_ctrl.horizon}'
                self.kl_ctrl = core_algos.AdaptiveKLController(init_kl_coef=config.algorithm.kl_ctrl.kl_coef,
                                                               target_kl=config.algorithm.kl_ctrl.target_kl,
                                                               horizon=config.algorithm.kl_ctrl.horizon)
            else:
                raise NotImplementedError
        else:
            self.kl_ctrl = core_algos.FixedKLController(kl_coef=0.)


        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
            AdvantageEstimator.OPO,
            AdvantageEstimator.GPO,
            AdvantageEstimator.GAE_STEP,
            AdvantageEstimator.GRPO_STEP,
            AdvantageEstimator.DrGRPO,
            AdvantageEstimator.STEP_only,
            AdvantageEstimator.PPO_STEP,
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataset_for_llama_and_gemma()
        self._create_dataloader()

    def _create_dataset_for_llama_and_gemma(self):
        """Create datasets for Llama and Gemma models with special handling"""
        # Check if model path contains 'llama' or 'gemma'
        if any(text in self.config.actor_rollout_ref.model.path.lower() for text in ['llama', 'gemma']):
            # llama/gemma tokenizer does not support truncation, so we use 'error' to raise error when the prompt is too long
            print(f"Detected Llama/Gemma model: {self.config.actor_rollout_ref.model.path}")
            
            # For Gemma, we only support specific format modes
            format_mode = self.config.reward_model.get('format_mode', 'Qwen')
            print(f"Current format_mode: {format_mode}")
            
            # Convert file paths to lists if they aren't already
            if not isinstance(self.config.data.train_files, (List, ListConfig)):
                self.config.data.train_files = [self.config.data.train_files]
            if not isinstance(self.config.data.val_files, (List, ListConfig)):
                self.config.data.val_files = [self.config.data.val_files]
            
            # Process and modify prompts for Llama/Gemma format
            def modify_prompt(row):
                """Modify prompt to add format instructions for Llama/Gemma models"""
                # Check if row is empty or already processed
                if not row or len(row) == 0:
                    return row
                
                # Check if first message is system prompt (has role='system')
                # If yes, remove it; if no (like your data), keep as is
                if row[0].get('role') == 'system':
                    row = row[1:]  # remove system prompt
                
                # Ensure we still have messages after potential system prompt removal
                if len(row) == 0:
                    return row
                
                # Add format instruction to the first user message
                row[0]['content'] = row[0]['content'] + "\nPlease reason step by step, and put your final answer within <answer> </answer>."
                
                # Add specific instructions for multiple choice datasets (optional)
                # if any(text in fn for text in ['MMLUPro', 'gpqa_diamond', 'WebInstruct-verified', 'SuperGPQA']):
                #     row[0]['content'] = row[0]['content'] + '\nPlease only provide the letter of the answer in the tags.'
                
                return row
            
            # Process train and val files
            for files in [self.config.data.train_files, self.config.data.val_files]:
                for fn in files:
                    if fn is None:
                        continue
                        
                    if not os.path.exists(fn):
                        print(f"WARNING: Data file not found: {fn}")
                        continue
                    
                    # Check if modified version already exists
                    if 'llama_and_gemma' in fn:
                        print(f"File already processed for Llama/Gemma: {fn}")
                        continue
                    
                    # Read and modify the data
                    df = pd.read_parquet(fn)
                    print(f"Processing {fn}, shape: {df.shape}")
                    
                    # Apply prompt modification
                    df['prompt'] = df['prompt'].apply(modify_prompt)
                    
                    # Save to new location with '_llama_and_gemma' suffix
                    if '/test/' in fn:
                        save_path = fn.replace('/test/', '/test_llama_and_gemma/')
                    elif '/train/' in fn:
                        save_path = fn.replace('/train/', '/train_llama_and_gemma/')
                    else:
                        # Fallback: add suffix to filename
                        base_dir = os.path.dirname(fn)
                        base_name = os.path.basename(fn)
                        save_path = os.path.join(base_dir, 'llama_and_gemma', base_name)
                    
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    assert save_path != fn, f"Save path same as input: {save_path=} {fn=}"
                    
                    print(f"Saving modified prompts to {save_path}")
                    df.to_parquet(save_path, index=False)
            
            # Update config to use modified files
            self.config.data.train_files = [
                file.replace('/train/', '/train_llama_and_gemma/') if '/train/' in file 
                else os.path.join(os.path.dirname(file), 'llama_and_gemma', os.path.basename(file))
                for file in self.config.data.train_files if file is not None
            ]
            self.config.data.val_files = [
                file.replace('/test/', '/test_llama_and_gemma/') if '/test/' in file
                else os.path.join(os.path.dirname(file), 'llama_and_gemma', os.path.basename(file))
                for file in self.config.data.val_files if file is not None
            ]
            
            print(f"Updated train_files: {self.config.data.train_files}")
            print(f"Updated val_files: {self.config.data.val_files}")

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, (
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."
        )

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }

            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"

                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(
                        f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'."
                    )

                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(
                        f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'. "
                        f"Please remove '{name}.{param}' because only '*_{param_per_gpu}'"
                        + "is supported (the former is deprecated)."
                    )

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )

            if self.use_reference_policy:
                # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(
                config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu, "critic"
            )

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(
                config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu, "reward_model"
            )

        # Actor
        # check if train_batch_size is larger than ppo_mini_batch_size
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert (
                    config.actor_rollout_ref.actor.ppo_mini_batch_size
                    % config.actor_rollout_ref.actor.ppo_micro_batch_size
                    == 0
                )
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean",
            "seq-mean-token-sum",
            "seq-mean-token-mean",
            "seq-mean-token-sum-norm",
        ], f"Invalid loss_agg_mode: {config.actor_rollout_ref.actor.loss_agg_mode}"

        # if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
        #     print("NOTICE: You have both enabled in-reward kl and kl loss.")
        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == "fsdp" and (
            config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1
            or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1
        ):
            assert config.actor_rollout_ref.model.use_remove_padding, (
                "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."
            )

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding, (
                    "When using sequence parallelism for critic, you must enable `use_remove_padding`."
                )

        if config.data.get("val_batch_size", None) is not None:
            print(
                "WARNING: val_batch_size is deprecated."
                + " Validation datasets are sent to inference engines as a whole batch,"
                + " which will schedule the memory themselves."
            )

        # check eval config
        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0, (
                "validation gen temperature should be greater than 0 when enabling do_sample"
            )

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self):
        from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
        # TODO: we have to make sure the batch size is divisible by the dp size


        self.train_dataset = RLHFDataset(parquet_files=self.config.data.train_files,
                                         tokenizer=self.tokenizer,
                                         prompt_key=self.config.data.prompt_key,
                                         max_prompt_length=self.config.data.max_prompt_length,
                                         filter_prompts=True,
                                         return_raw_chat=self.config.data.get('return_raw_chat', False),
                                         truncation='error')
        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            print(f"We shuffle the training data...")
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get('seed', 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            print(f"We do not shuffle the training data...")
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = DataLoader(dataset=self.train_dataset,
                                           batch_size=self.config.data.train_batch_size,
                                           drop_last=True,
                                           collate_fn=collate_fn,
                                           sampler=sampler)
        print(f"{self.config.data.val_files=} {type(self.config.data.val_files)=}")
        if not isinstance(self.config.data.val_files, (List, ListConfig)):
            parquet_files = [self.config.data.val_files]
        else:
            parquet_files = self.config.data.val_files

        parquet_files = copy.deepcopy(parquet_files)
        # self.config.data.val_files = self.config.data.val_files if isinstance(self.config.data.val_files, list) else [self.config.data.val_files]
        self.val_datasets = []
        self.val_dataloaders = []
        self.val_names = []
        for idx, val_file in enumerate(parquet_files):
            print(f"Working on {val_file=}")
            # Create dataset for current file
            val_dataset = RLHFDataset(
                parquet_files=val_file,  
                tokenizer=self.tokenizer,
                prompt_key=self.config.data.prompt_key,
                max_prompt_length=self.config.data.get('val_max_prompt_length', 3072),
                filter_prompts=False,
                return_raw_chat=self.config.data.get('return_raw_chat', False),
                truncation='error'
            )
            
            # Create dataloader for current dataset
            val_dataloader = DataLoader(
                dataset=val_dataset,
                batch_size=len(val_dataset),  # Use full dataset size as batch size
                shuffle=False,
                drop_last=False,
                collate_fn=collate_fn
            )
            
            self.val_datasets.append(val_dataset)
            self.val_dataloaders.append(val_dataloader)
            self.val_names.append(os.path.basename(val_file).replace('.', '_'))



        assert len(self.train_dataloader) >= 1
        for i in range(len(self.val_dataloaders)):
            assert len(self.val_dataloaders[i]) >= 1

        print(f'Size of train dataloader: {len(self.train_dataloader)}')
        print(f'Total number of training samples: {len(self.train_dataloader.dataset)}')
        for i, val_dataloader in enumerate(self.val_dataloaders):
            print(f'Size of val dataloader {i+1}/{len(self.val_dataloaders)}: {len(val_dataloader)}')

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f'Total training steps: {self.total_training_steps}')

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps


    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = 10

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []
        for idx, val_dataloader in enumerate(self.val_dataloaders):
            for test_data in val_dataloader:
                test_batch = DataProto.from_single_dict(test_data) # RZ: The validation dataset has only one batch.

                # repeat test batch
                test_batch = test_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
                )

                # we only do validation on rule-based rm
                if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                    return {}

                # Store original inputs
                input_ids = test_batch.batch["input_ids"] # RZ: tensor. shape = bsz * seq length.
                # TODO: Can we keep special tokens except for padding tokens?
                input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
                sample_inputs.extend(input_texts) 

                test_gen_batch = test_batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids"],
                ) 
                test_gen_batch.meta_info = {
                    "eos_token_id": self.tokenizer.eos_token_id,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "recompute_log_prob": False,
                    "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                    "validate": True,
                }
                print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

                # pad to be divisible by dp_size
                test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded) 

                # unpad
                test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
                print("validation generation end")

                # Store generated outputs
                output_ids = test_output_gen_batch.batch["responses"]
                output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
                sample_outputs.extend(output_texts)

                test_batch = test_batch.union(test_output_gen_batch)

                # evaluate using reward_function
                result = self.val_reward_fn(test_batch, return_dict=True) # RZ: If we use default reward fuxtion for DAPO or AIME, the reward is the rule-based reward + length penalty.
                reward_tensor = result["reward_tensor"] # RZ: tensor. Shape = bsz * response's length.
                scores = reward_tensor.sum(-1).cpu().tolist() # RZ: length = bsz. In AIME, we already repeat every question for 30 times so here is 960.
                sample_scores.extend(scores)

                reward_extra_infos_dict["reward"].extend(scores)
                if "reward_extra_info" in result:
                    for key, lst in result["reward_extra_info"].items(): # RZ: keys = score, acc, pred
                        reward_extra_infos_dict[key].extend(lst)

                data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_inputs, reward_extra_infos_dict) 
        # RZ: defaultdict(lambda: defaultdict(lambda: defaultdict(list))). data source ('math_dapo') -> variable ('acc', 'reward') -> metric ('mean@32', 'maj@32', 'best@32') -> value (list of float).
        metric_dict = {}

        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val
        return metric_dict

    def init_workers(self):
        """Init resource pool and worker group"""
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy], config=self.config.actor_rollout_ref, role="ref"
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        self.wg_dicts = []
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, **wg_kwargs
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            # keep the referece of WorkerDict to support ray >= 2.31. Ref: https://github.com/ray-project/ray/pull/45699
            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir,
                                                f'global_step_{self.global_steps}')
        actor_local_path = os.path.join(local_global_step_folder, 'actor')

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(
            self.config.trainer.default_hdfs_dir, f'global_step_{self.global_steps}', 'actor')
        self.actor_rollout_wg.save_checkpoint(actor_local_path,
                                              actor_remote_path,
                                              self.global_steps,
                                              remove_previous_ckpt=self.config.trainer.remove_previous_ckpt_in_save)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, 'critic')
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(
                self.config.trainer.default_hdfs_dir, f'global_step_{self.global_steps}', 'critic')
            self.critic_wg.save_checkpoint(critic_local_path,
                                           critic_remote_path,
                                           self.global_steps,
                                           remove_previous_ckpt=self.config.trainer.remove_previous_ckpt_in_save)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, 'data.pt')
        import dill
        torch.save(self.train_dataloader, dataloader_local_path, pickle_module=dill)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir,
                                                           'latest_checkpointed_iteration.txt')
        with open(local_latest_checkpointed_iteration, 'w') as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == 'disable' or self.config.trainer.get('val_only', False) is True:
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            NotImplementedError('load from hdfs is not implemented yet')
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == 'auto':
            if global_step_folder is None:
                print('Training from scratch')
                return 0
        elif self.config.trainer.resume_mode == 'resume_path':
            print(f"Resume path")
            assert isinstance(self.config.trainer.resume_mode, str), "resume ckpt must be str type"
            assert 'global_step_' in self.config.trainer.resume_from_path, "resume ckpt must specify the global_steps"
            global_step_folder = self.config.trainer.resume_from_path
            if not os.path.isabs(global_step_folder):
                working_dir = os.getcwd()
                global_step_folder = os.path.join(working_dir, global_step_folder)
        else:
            if not (self.config.trainer.resume_from_path and global_step_folder is not None):
                assert isinstance(self.config.trainer.resume_mode, str), "resume ckpt must be str type"
                assert 'global_step_' in self.config.trainer.resume_mode, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_mode
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)


        print(f'Load from checkpoint folder: {global_step_folder}')
        # set global step
        self.global_steps = int(global_step_folder.split('global_step_')[-1])

        print(f'Setting global step to {self.global_steps}')
        print(f'Resuming from {global_step_folder}') 



        actor_path = os.path.join(global_step_folder, 'actor')
        critic_path = os.path.join(global_step_folder, 'critic')
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path,
                                              del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path,
                                           del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, 'data.pt')
        self.train_dataloader = torch.load(dataloader_local_path, weights_only=False)
        if isinstance(self.train_dataloader.dataset, RLHFDataset):
            self.train_dataloader.dataset.resume_dataset_state()
    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile()
            if self.use_critic:
                self.critic_wg.start_profile()
            if self.use_rm:
                self.rm_wg.start_profile()

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()
            if self.use_rm:
                self.rm_wg.stop_profile()
    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen"):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size,)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(
            global_seqlen_lst, k_partitions=world_size, equal_size=True
        )
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.training_start_time = time.time()
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                batch: DataProto = DataProto.from_single_dict(batch_dict)
                # print("----batch----", batch)
                # pop those keys for generation # RZ: exclude the multi-modal inputs.
                gen_batch = batch.pop(
                    batch_keys=["input_ids", "attention_mask", "position_ids"],
                    non_tensor_batch_keys=["raw_prompt_ids"],
                )
                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # generate a batch
                    with _timer("gen", timing_raw):
                        gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                            batch = batch.union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(batch)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del gen_baseline_batch, gen_baseline_output

                    batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True) # 1111 2222 3333
                    batch = batch.union(gen_batch_output) ### WWW: # 1111 2222 3333
                    batch.batch["response_mask"] = compute_response_mask(batch)
                    # balance the number of valid tokens on each dp rank.
                    # Note that this breaks the order of data inside the batch.
                    # Please take care when you implement group based adv computation such as GRPO and rloo
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics) ### WWW: # 123 123 123 123 -----> shuffle

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    # recompute old_log_probs
                    with _timer("old_log_prob", timing_raw):

                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropy"]
                        response_masks = batch.batch["response_mask"]
                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(
                            loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode
                        )
                        old_log_prob_metrics = {"actor/entropy_loss": entropy_loss.detach().item()}
                        metrics.update(old_log_prob_metrics)
                        ########################
                        prompt_len = batch.batch['prompts'].size(1)
                        resp_len = batch.batch['responses'].size(1)

                        
                        ########################
                        old_log_prob.batch.pop("entropy")
                        batch = batch.union(old_log_prob)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with _timer("ref", timing_raw):
                            ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # compute values
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with _timer("adv", timing_raw):
                        if self.config.algorithm.get("use_step_prob_reward", False):
                            ### WWW:rule base reward ######
                            reward_result = self.reward_fn(batch, return_dict=True)
                            outcome_r = reward_result["reward_tensor"]
                            extra = reward_result.get("reward_extra_info", {})
                            batch.batch["token_level_scores"] = outcome_r 
                            print("*** token_level_scores ***") 
                            print(outcome_r.sum(dim=-1)[:100])
                            ### WWW:rule base reward ######

                            k = int(self.config.algorithm.get("step_prob_reward_k", 4))
                            min_gap = int(self.config.algorithm.get("step_prob_reward_min_gap", 20))
                            assign_mode = self.config.algorithm.get("step_prob_reward_assign_mode", "segment_last_token")
                            # print("batch.non_tensor_batch", batch.non_tensor_batch.keys())
                            # print("non_tensor_batch", batch.non_tensor_batch)
                            
                            ground_truth_list = []
                            for rm in batch.non_tensor_batch['reward_model']:
                                if 'ground_truth' in rm:
                                    # print("DEBUG rm['ground_truth']:", rm['ground_truth'], type(rm['ground_truth']))
                                    ground_truth_list.append(str(rm['ground_truth']['target']))
                                else:
                                    raise ValueError("No ground_truth")
                            # 用上面 old_log_prob 段缓存的响应熵做切分
                            scores,step_level_values, cut_counts_for_log = self.compute_step_prob_rewards(
                                batch=batch,
                                ground_truth_list=ground_truth_list,
                                response_entropy=entropys,  # [B, R]
                                k=k, min_gap=min_gap, assign_mode=assign_mode
                            )
                            batch.batch["values"] = scores
                            self._log_step_details(
                                  global_step=self.global_steps,
                                  step_values=step_level_values,
                                  cut_counts=cut_counts_for_log,
                                  rewards=outcome_r.sum(dim=-1),
                                  entropies=entropys,
                                  batch=batch,
                                  log_dir=f"training_step_logs_{self.config.trainer.experiment_name}"
                              )

                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]
                            
                            # breakpoint()

                            batch = compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                gamma=self.config.algorithm.gamma,
                                lam=self.config.algorithm.lam,
                                num_repeat=self.config.actor_rollout_ref.rollout.n,
                                count_down=cut_counts_for_log
                            )

                        else:
                            if self.use_rm:
                                # we first compute reward model score
                                reward_tensor = self.rm_wg.compute_rm_score(batch)
                                batch = batch.union(reward_tensor)

                            # we combine with rule-based rm
                            reward_extra_infos_dict: dict[str, list]
                            try:
                                # breakpoint()
                                reward_result = self.reward_fn(batch, return_dict=True)
                                # breakpoint()
                                reward_tensor = reward_result["reward_tensor"]
                                reward_extra_infos_dict = reward_result["reward_extra_info"]
                            except Exception as e:
                                print(f"Error in reward_fn: {e}")
                                reward_tensor = self.reward_fn(batch)
                                reward_extra_infos_dict = {}
                            print("===reward tensor===", reward_tensor)
                            batch.batch["token_level_scores"] = reward_tensor

                            print(f"{list(reward_extra_infos_dict.keys())=}")
                            if reward_extra_infos_dict:
                                batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                            # # compute rewards. apply_kl_penalty if available
                            # if not self.config.actor_rollout_ref.actor.get('use_kl_loss', False):
                            #     # batch, kl_metrics = apply_kl_penalty(
                            #     #     batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            #     # )
                            #     # metrics.update(kl_metrics)、
                            #     print("no")
                            # else:
                            self._log_step_details(
                                  global_step=self.global_steps,
                                  step_values=None,
                                  cut_counts=None,
                                  rewards=reward_tensor.sum(dim=-1),
                                  entropies=entropys,
                                  batch=batch,
                                  log_dir=f"training_step_logs_{self.config.trainer.experiment_name}"
                              )
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                            # compute advantages, executed on the driver process
                        
                            batch = compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                gamma=self.config.algorithm.gamma,
                                lam=self.config.algorithm.lam,
                                num_repeat=self.config.actor_rollout_ref.rollout.n
                            )

                    # update critic
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        # update actor
                        with _timer("update_actor", timing_raw):
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    # validate
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                # collect metrics
                non_training_labels = ['testing', 'save_checkpoint']
                time_pure_training = timing_raw['step']
                for label in non_training_labels:
                    if label in timing_raw.keys():
                        time_pure_training -= timing_raw[label]
                timing_raw['time_pure_training'] = time_pure_training
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                ## WWW: collect the distribution of response length in the batch
                log_response_length_hist_to_swanlab(batch)
                ####
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                timing_raw = defaultdict(float)  # clear timing

                batch = None
                num_prompt_in_batch = 0

                # Add total training time to metrics
                current_time = time.time()
                metrics["train/total_training_time_seconds"] = current_time - self.training_start_time
                metrics["train/global_steps"] = self.global_steps
                # metrics['train/num_prompts_in_batch'] = num_prompt_in_batch

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                progress_bar.update(1)
                self.global_steps += 1

    def _pick_k_uniform_snap_peaks(self,
                               entropy_vec: torch.Tensor,
                               valid_len: int,
                               k: int,
                               snap_window: int | None = None,
                               prefer_near_anchor: bool = True) -> list[int]:
        """
        基于“均分锚点 + 附近吸附到高熵”的 k 段分割。
        返回升序段末索引（response 局部坐标），最后一个恒为 L-1。
        在实现上对以下情况做了鲁棒处理：
        - entropy_vec 实际长度 < valid_len
        - 窗口被截断导致局部长度 != (b-a)
        - tie-break 在局部坐标中进行，避免长度不一致
        """
        # 展平并确定真正可用长度
        e_full = entropy_vec.detach().flatten()
        e_len = int(e_full.shape[0])
        L = int(valid_len)
        if L <= 0 or k <= 0:
            return []
        if L/k <= 2: # WWW:处理报错特殊情况
            return [0] * k
        k_eff = min(k, L)
        # 等间距段末锚点（含最后一个 L-1）
        anchors = [max(0, min(L - 1, round((j * L) / k_eff) - 1)) for j in range(1, k_eff + 1)]
        anchors[-1] = L - 1

        if snap_window is None:
            snap_window = max(1, L // (4 * max(1, k_eff)))

        cuts: list[int] = []
        taken = set()
        prev = -1

        for t in anchors:
            # 窗口在实际 L 内裁剪
            a = max(0, t - snap_window)
            b = min(L, t + snap_window + 1)
            local = e_full[a:b]              # [local_len]
            local_len = int(local.shape[0])

            if local_len == 0:
                j = t
            else:
                if prefer_near_anchor:
                    # 在局部坐标系进行 tie-break
                    t_local = min(max(t - a, 0), local_len - 1)
                    rel_idx = torch.arange(local_len, device=local.device)
                    dist = (rel_idx - t_local).abs().float() / (snap_window + 1e-6)
                    score = local - 1e-6 * dist
                    off = int(torch.argmax(score).item())
                    j = a + off
                else:
                    off = int(torch.argmax(local).item())
                    j = a + off

            # 单调性与边界修正
            j = int(j)
            if j <= prev:
                j = prev + 1
            if j >= L:
                j = L - 1

            is_last = (t == anchors[-1])
            if (not is_last) and (j == L - 1):
                j = max(prev + 1, L - 2)

            # 避免重复与非严格递增
            while (j in taken) or (j <= prev):
                j += 1
                if j >= (L - 1 if not is_last else L):
                    j = min(L - 1, max(prev + 1, j))
                    break

            cuts.append(j)
            taken.add(j)
            prev = j

        # 明确最后一个 cut 是 L-1
        cuts[-1] = L - 1

        # 去重 + 严格递增（极端情况下段数可能少于 k）
        uniq: list[int] = []
        for x in cuts:
            if len(uniq) == 0 or x > uniq[-1]:
                uniq.append(x)
        return uniq

    def _pick_k_entropy_peaks_with_gap(self,
                                    entropy_vec: torch.Tensor,
                                    valid_len: int,
                                    k: int,
                                    top_ratio: float = 0.2,
                                    min_gap: int = 50) -> list[int]:
        """
        从熵向量中选择k-1个分割点。
        从高熵标记中选择点，确保它们之间、与开头和结尾之间有最小间隔。
        返回排序后的片段结束索引列表。
        """
        e_full = entropy_vec.detach().flatten()
        L = int(valid_len)

        # 如果序列太短或k无效，则返回空列表或使用备用方案
        if k <= 1:
            return []  # 

        # 备用条件：如果总长度不足以容纳k-1个间隔，则使用均匀分割
        if L < min_gap * (k - 1):
            # 这个备用方案很好，我们保留它
            return self._pick_k_uniform_snap_peaks(
                entropy_vec=entropy_vec,
                valid_len=valid_len,
                k=k,
                snap_window=None,
                prefer_near_anchor=True
            )

        # 1. 获取高熵候选
        top_k_candidates = max(1, int(L * top_ratio))
        entropy_slice = e_full[:L]
        _, top_indices = torch.topk(entropy_slice, top_k_candidates, largest=True)

        # 2. 过滤候选以强制从开头和结尾的间隔
        #    - 在`idx`处分割意味着第一个片段长度为`idx+1`。我们希望`idx+1 >= min_gap`。
        #    - 我们也不希望候选点离最后一个标记(L-1)太近。
        candidate_indices = sorted([
            idx.item() for idx in top_indices 
            if (min_gap - 1) <= idx < (L - 1 - min_gap)
        ])

        # 3. 贪心选择尊重点间间隔的点
        selected = []
        if candidate_indices:  # 如果过滤后仍有候选
            # 由于预过滤，第一个候选总是有效的
            selected.append(candidate_indices[0]) 
            for idx in candidate_indices[1:]:
                if len(selected) >= k - 1:
                    break
                if idx - selected[-1] >= min_gap:
                    selected.append(idx)

        # 4. 如果找不到足够的点，则回退到均匀分段
        if len(selected) < k - 1:
            anchors = [round((j * L) / k) - 1 for j in range(1, k)]
            cuts = [min(max(0, a), L - 2) for a in anchors]
        else:
            # 我们只需要前k-1个点
            cuts = selected[:k-1]

        # 5. 总是添加最后一个标记作为最终片段的结尾
        cuts.append(L - 1)
        
        # 6. 去重并确保严格递增
        uniq: list[int] = []
        for x in sorted(cuts):
            if not uniq or x > uniq[-1]:
                uniq.append(x)
                
        return uniq
        
    def _pick_topk_peaks_with_gap(self,
                                entropy_vec: torch.Tensor,
                                valid_len: int,
                                k: int,
                                min_gap: int = 16) -> list[int]:
        """
        在 response 熵向量里挑前 k 个峰值，保持最小间隔，返回升序索引（以 response 局部索引计）。
        额外保证最后一个切分点落在最后一个有效 token（便于覆盖到结尾）。
        """
        L = int(valid_len)
        if L <= 0:
            return [0]
        scores = entropy_vec[:L].detach().cpu().tolist()
        selected, suppressed = [], [False] * L

        for _ in range(k):
            best_score, best_idx = None, None
            for i, s in enumerate(scores):
                if not suppressed[i] and (best_score is None or s > best_score):
                    best_score, best_idx = s, i
            if best_idx is None:
                break
            selected.append(best_idx)
            l = max(0, best_idx - min_gap)
            r = min(L, best_idx + min_gap + 1)
            for j in range(l, r):
                suppressed[j] = True

        # 确保覆盖最后一个 token
        if len(selected) == 0 or selected[-1] != L - 1:
            selected.append(L - 1)
        return sorted(set(selected))

    def _adaptive_segment_by_entropy_density(self,
                                           entropy_vec: torch.Tensor,
                                           valid_len: int,
                                           top_ratio: float = 0.05,
                                           min_points_per_seg: int = 3,
                                           min_gap: int = 16,
                                           min_seg_len: int = 20,
                                           max_seg_len: int = 300) -> list[int]:
        """
        自适应分段：每段至少包含 min_points_per_seg 个高熵点（最低保障+灵活）。
        
        策略：
        1. 找到 top_ratio% 的高熵候选点
        2. 过滤掉间隔 < min_gap 的点
        3. 从左到右贪心分段，每段收集至少 min_points_per_seg 个高熵点
        4. 如果段长超过 max_seg_len，强制切分
        5. 如果高熵点太少，回退到均匀分段
        
        返回：段末索引列表（response 局部坐标），最后一个恒为 L-1
        """
        L = int(valid_len)
        e_vec = entropy_vec[:L].detach()
        
        # 边界检查
        if L <= min_seg_len:
            return [L - 1]  # 太短，只有一段
        
        # 1. 找到 top ratio% 高熵候选
        n_candidates = max(min_points_per_seg, int(L * top_ratio))
        n_candidates = min(n_candidates, L)  # 不超过总长度
        _, top_indices = torch.topk(e_vec, n_candidates, largest=True)
        candidates = sorted(top_indices.tolist())
        
        # 2. 过滤掉过近的点（保持 min_gap）
        filtered = []
        for idx in candidates:
            if len(filtered) == 0 or idx - filtered[-1] >= min_gap:
                filtered.append(idx)
        
        # 3. 如果高熵点太少，回退到均匀分段
        if len(filtered) < min_points_per_seg:
            # 根据长度自适应段数
            n_segs = max(1, L // max_seg_len)
            return self._pick_k_uniform_snap_peaks(
                entropy_vec=entropy_vec,
                valid_len=valid_len,
                k=n_segs,
                snap_window=None,
                prefer_near_anchor=True
            )
        
        # 4. 贪心分段：每段至少包含 min_points_per_seg 个高熵点
        segment_ends = []
        current_seg_start = 0
        points_in_current_seg = []
        
        for point_idx in filtered:
            points_in_current_seg.append(point_idx)
            
            # 检查是否满足切分条件
            should_cut = False
            
            # 条件1：已收集足够高熵点
            if len(points_in_current_seg) >= min_points_per_seg:
                should_cut = True
            
            # 条件2：段长超过最大限制（强制切分）
            if point_idx - current_seg_start > max_seg_len:
                should_cut = True
            
            # 执行切分
            if should_cut:
                segment_ends.append(point_idx)
                current_seg_start = point_idx + 1
                points_in_current_seg = []
        
        # 5. 处理剩余部分：确保最后一段覆盖到 L-1
        if len(segment_ends) == 0 or segment_ends[-1] != L - 1:
            # 如果还有未分配的高熵点，把最后一个加进来
            if len(points_in_current_seg) > 0:
                segment_ends.append(points_in_current_seg[-1])
            # 确保覆盖到最后
            if segment_ends[-1] != L - 1:
                segment_ends.append(L - 1)
        
        # 6. 去重并严格递增
        uniq = []
        for x in segment_ends:
            if len(uniq) == 0 or x > uniq[-1]:
                uniq.append(x)
        
        # 7. 最后的安全检查：确保至少有一个段
        if len(uniq) == 0:
            uniq = [L - 1]
        
        return uniq

    def _build_context_gt_batch(self,
                            batch: DataProto,
                            ground_truth_list: list[str],
                            cut_counts: list[list[int]],
                            start_answer='<answer>',
                                end_answer='</answer>') -> DataProto:
        """
        构造 (B*(k+1)) 条样本：prompt + response_prefix + <answer> GT </answer> eos
        利用 replace_answer_with_gt_batch 批量生成，再封装为 DataProto 返回。
        """
        prompts_ids = batch.batch['prompts']     # [B, P]
        responses_ids = batch.batch['responses'] # [B, R]
        B = prompts_ids.size(0)
        R = responses_ids.size(1)

        pad_id =self.tokenizer.pad_token_id

        merged_prompts, merged_responses, gt_repeated, merged_input_ids = [], [], [], []


        for i in range(B):
            prompt_ids = prompts_ids[i]
            resp_ids = responses_ids[i]
            if all(c == 0 for c in cut_counts[i]):
                for _ in range(k + 1):
                    resp_prefix = resp_ids.clone()
                    input_ids = torch.cat([prompt_ids, resp_prefix], dim=0)
                    
                    merged_prompts.append(prompt_ids.clone())
                    merged_responses.append(resp_prefix)
                    gt_repeated.append(ground_truth_list[i])
                    merged_input_ids.append(input_ids)
            else:
                for c in cut_counts[i]:
                    c = int(c)
                    if c < 0:
                        c = 0
                    elif c > R:
                        c = R

                    # 取前缀并右补到 R
                    resp_prefix = resp_ids[:c]  # [c]
                    pad_right = R - resp_prefix.size(0)
                    if pad_right > 0:
                        resp_prefix = F.pad(resp_prefix, (0, pad_right), value=pad_id)  # -> [R]
                    
                    input_ids = torch.cat([prompt_ids, resp_prefix], dim=0)

                    merged_prompts.append(prompt_ids.clone())   # [P]
                    merged_responses.append(resp_prefix)        # [R]
                    gt_repeated.append(ground_truth_list[i])
                    merged_input_ids.append(input_ids)  

        
        stub_batch = DataProto.from_single_dict({
            'prompts': torch.stack(merged_prompts, dim=0),
            'responses': torch.stack(merged_responses, dim=0),
            'input_ids': torch.stack(merged_input_ids, dim=0), 
        })
        # breakpoint()

        # 真正构造 “prompt + 前缀 + <answer> GT </answer> eos”
        batch_results = self.replace_answer_with_gt_batch(
            gen_ids_batch=stub_batch.batch['input_ids'],       # dummy, 仅用于 batch 维度
            gen_response_batch=stub_batch.batch['responses'],
            ground_truth_batch=gt_repeated,
            prompts_batch_shape=prompts_ids.shape[-1],
            eos_token_str=self.tokenizer.eos_token,
            pad_token_str=self.tokenizer.pad_token,
            max_length=self.config.data.max_prompt_length + self.config.data.max_response_length,
            suffix=''  # 使用默认字段名
        )

        # 封装为 DataProto
        pr_batch = DataProto.from_single_dict(batch_results)
        return pr_batch

    def compute_step_prob_rewards(self,
                              batch: DataProto,
                              ground_truth_list: list[str],
                              response_entropy: torch.Tensor,
                              k: int = 4,
                              min_gap: int = 16,
                              assign_mode: str = 'segment_last_token') -> torch.Tensor:
        """
        计算 step-level probability reward，返回与 batch.input_ids 对齐的 token_level_scores (float32)。

        参数：
        - response_entropy: [B, R] 的响应部分逐 token 熵（仅响应段）
        """
        device = batch.batch['input_ids'].device
        B = batch.batch['responses'].size(0)
        prompt_len = batch.batch['prompts'].size(1)
        resp_len   = batch.batch['responses'].size(1)

        # 有效长度（部分响应可能被 padding）
        attn_resp  = batch.batch['attention_mask'][:, -resp_len:]
        valid_lens = attn_resp.sum(-1).tolist()  # List[int], <= resp_len


        # 1) 选切点（以响应局部索引计），再转成“前缀 token 数”
        cut_counts: list[list[int]] = []
        step_rule = self.config.algorithm.get("step_rule", "uniform")
        
        for i in range(B):
            if step_rule == "top10":
                ends = self._pick_k_entropy_peaks_with_gap(
                    entropy_vec=response_entropy[i],
                    valid_len=int(valid_lens[i]),
                    k=k,
                    top_ratio=0.1,
                    min_gap=min_gap
                )
            elif step_rule == "adaptive":
                # 自适应分段：每段至少包含 min_points_per_seg 个高熵点
                ends = self._adaptive_segment_by_entropy_density(
                    entropy_vec=response_entropy[i],
                    valid_len=int(valid_lens[i]),
                    top_ratio=self.config.algorithm.get("adaptive_top_ratio", 0.05),
                    min_points_per_seg=self.config.algorithm.get("min_points_per_seg", 3),
                    min_gap=min_gap,
                    min_seg_len=self.config.algorithm.get("min_seg_len", 20),
                    max_seg_len=self.config.algorithm.get("max_seg_len", 300)
                )
            else:  # uniform
                ends = self._pick_k_uniform_snap_peaks(
                    entropy_vec=response_entropy[i],
                    valid_len=int(valid_lens[i]),
                    k=k,                      
                    snap_window=None,         
                    prefer_near_anchor=True   
                )
            cut_counts.append([0] + [e + 1 for e in ends]) 
        # print("====cut_counts====",cut_counts)
        # 2) 构造 (B*(k+1)) 的 batch（每个样本包含 V0..Vk 的上下文）

        pr_batch = self._build_context_gt_batch(
            batch=batch,
            ground_truth_list=ground_truth_list,
            cut_counts=cut_counts
        )
        
        # 3) Padding 处理：确保可以被 GPU 数量整除
        world_size = self.actor_rollout_wg.world_size
        original_pr_batch_size = pr_batch.batch['input_ids'].size(0)
        pr_batch_padded, pad_size = pad_dataproto_to_divisor(pr_batch, world_size)
        
        # print(f"[DEBUG] Original pr_batch size: {original_pr_batch_size}, Padded: {original_pr_batch_size + pad_size}, World size: {world_size}")
        
        # 4) 前向一次得到每条上下文的 GT token 对数概率均值 => V_j
        # breakpoint()
        pr_old_padded = self.actor_rollout_wg.compute_log_prob(pr_batch_padded)
        
        # 5) Unpadding：去除填充部分
        pr_old = unpad_dataproto(pr_old_padded, pad_size=pad_size)
 
        log_probs = pr_old.batch['old_log_probs'].to(device)        # [B*(k+1), L]
        gt_mask   = pr_batch.batch['ground_truth_mask'].to(device)  # [B*(k+1), R_mask]
        # V: [B*(k+1)]
        V = (torch.exp(log_probs) * gt_mask).sum(-1) / (gt_mask.sum(-1) + 1e-8)

        Vs: list[list[float]] = [] ### WWW: [bs*(k+1)] -> [bs, k+1]
        idx = 0
        for i in range(B):
            cnt = len(cut_counts[i])
            Vs.append(V[idx:idx+cnt].tolist())
            idx += cnt
        # print(f"*** STEP-Level Value:{Vs[:200]} ***")
        # 4) 回填 token-level scores 到原 batch.input_ids 对齐的二维张量 -->  WWW: token-level VALUE
        scores = torch.zeros_like(batch.batch['responses'], dtype=torch.float32, device=device)
        for i in range(B):
            # r_j = V_j - V_{j-1}, j = 1..k
            if all(c == 0 for c in cut_counts[i]):
                continue
            rs = [Vs[i][j] - Vs[i][j-1] for j in range(1, len(Vs[i]))]  # 长度 k
            seg_ends = [c - 1 for c in cut_counts[i][1:]]  # 响应局部索引
            prev = 0
 
            for r, end_idx in zip(rs, seg_ends):
                scores[i, end_idx] = r 
        return scores, Vs, cut_counts



    def replace_answer_with_gt_batch(
        self,
        gen_ids_batch,
        gen_response_batch,
        ground_truth_batch,
        prompts_batch_shape,
        eos_token_str,
        pad_token_str,
        max_length,
        suffix
    ):
        batch_size = len(gen_ids_batch)

        gen_texts = self.tokenizer.batch_decode(gen_ids_batch, skip_special_tokens=False)
        gen_response_texts = self.tokenizer.batch_decode(gen_response_batch, skip_special_tokens=False)
        gen_texts = [replace_left_and_right_str(text, pad_token_str) for text in gen_texts]
        gen_response_texts = [replace_left_and_right_str(text, pad_token_str) for text in gen_response_texts]

        new_texts = []
        all_new_responses = []
        
        # 根据 format_mode 确定使用的标签格式
        format_mode = self.config.reward_model.get('format_mode', 'Qwen')
        use_answer_tags = format_mode in ['gemma', 'llama']  # Gemma 和 Llama 使用 <answer> 标签
        
        for i in range(batch_size):
            full_text = gen_texts[i]
            response_text = gen_response_texts[i].rstrip(eos_token_str)
            gt = ground_truth_batch[i].strip()
            
            # 根据格式选择标签
            if use_answer_tags:
                # Gemma/Llama 使用 <answer></answer> 标签
                formatted_gt = f"<answer>{gt}</answer>"
                old_answer, _ = extract_answer_expr(response_text)
                if old_answer:
                    new_response_text = response_text.replace(old_answer, formatted_gt)
                else:
                    # 控制拼接后的 response 长度不要超限
                    response_ids = self.tokenizer.encode(response_text, add_special_tokens=False)
                    gt_ids = self.tokenizer.encode(" " + formatted_gt, add_special_tokens=False)
                    total_len = len(response_ids) + len(gt_ids)
                    if total_len > self.config.data.max_response_length:
                        allowed_len = self.config.data.max_response_length - len(gt_ids)
                        response_ids = response_ids[:allowed_len]
                        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=False)
                    new_response_text = response_text + " " + formatted_gt
            else:
                # Qwen 等使用 \boxed{} 标签
                if len(gt) < 3:
                    formatted_gt = f" \\boxed{{{ gt }}} "
                else:
                    formatted_gt = f"\\boxed{{{gt}}}"
                
                old_boxed, _ = extract_boxed_expr(response_text)
                if old_boxed:
                    new_response_text = response_text.replace(old_boxed, formatted_gt)
                else:
                    # 控制拼接后的 response 长度不要超限
                    response_ids = self.tokenizer.encode(response_text, add_special_tokens=False)
                    gt_ids = self.tokenizer.encode(" " + formatted_gt, add_special_tokens=False)
                    total_len = len(response_ids) + len(gt_ids)
                    if total_len > self.config.data.max_response_length:
                        allowed_len = self.config.data.max_response_length - len(gt_ids)
                        response_ids = response_ids[:allowed_len]
                        response_text = self.tokenizer.decode(response_ids, skip_special_tokens=False)
                    new_response_text = response_text + " " + formatted_gt
            
            # 拼接成完整新文本（替换原来的 response）
            if self.config.reward_model.get('format_mode', 'Qwen') == 'Qwen':
                assistant_tag = "<|im_start|>assistant\n"
            elif self.config.reward_model.get('format_mode', 'Qwen') == 'R1_distill':
                assistant_tag =  "<｜Assistant｜><think>\n"
            elif self.config.reward_model.get('format_mode', 'Qwen') == 'llama':
                assistant_tag =  'assistant<|end_header_id|>\n' + '\n'
            elif self.config.reward_model.get('format_mode', 'Qwen') == 'gemma':
                # Gemma uses this format: <start_of_turn>model\n
                assistant_tag = '<start_of_turn>model\n'
            else:
                # Default fallback
                assistant_tag = "<|im_start|>assistant\n"
            #print("full_text", full_text)
            if assistant_tag not in full_text:
                raise ValueError(f"Missing assistant tag '{assistant_tag}' in generated full text. Format mode: {self.config.reward_model.get('format_mode', 'Qwen')}")
            split_pos = full_text.rfind(assistant_tag) + len(assistant_tag)
            new_text = full_text[:split_pos] + new_response_text + eos_token_str
            new_texts.append(new_text)
            all_new_responses.append(new_response_text)

        # print("=== Ground Truth Samples ===")
        # print(total_ground_truth)
        # --- Tokenize new_texts and build tensors ---
        batch_input_data = self.tokenizer(
            new_texts, return_tensors='pt', add_special_tokens=False,
            padding=True, truncation=True,
            max_length=max_length
        )
        batch_input_ids = batch_input_data['input_ids']
        batch_attention_mask = batch_input_data['attention_mask']

        # --- 定位 assistant 作为 response 起点 ---
        pos_start_resp_batch = self.batch_locate_substring_tokens(new_texts, assistant_tag)

        # --- 根据格式定位 GT 标签位置 ---
        if use_answer_tags:
            # Gemma/Llama: 定位 <answer>gt</answer>
            pos_gt_batch = self.batch_locate_substring_tokens(new_texts, [f"<answer>{gt}</answer>" for gt in ground_truth_batch])
        else:
            # Qwen: 定位 \boxed{gt}
            pos_gt_batch = self.batch_locate_substring_tokens(new_texts, [f"\\boxed{{{gt}}}" for gt in ground_truth_batch])

        # --- 构建 batch 数据 ---
        results = {
            f'prompts{suffix}': [],
            f'responses{suffix}': [],
            f'input_ids{suffix}': [],
            f'attention_mask{suffix}': [],
            f'position_ids{suffix}': [],
            f'ground_truth_mask{suffix}': [],
        }

        # 根据格式预计算前缀和后缀的token长度
        if use_answer_tags:
            # <answer></answer> 格式
            prefix_str = "<answer>"
            suffix_str = "</answer>"
        else:
            # \boxed{} 格式
            prefix_str = "\\boxed{"
            suffix_str = "}"
        
        prefix_ids = self.tokenizer.encode(prefix_str, add_special_tokens=False)
        prefix_len = len(prefix_ids)
        suffix_ids = self.tokenizer.encode(suffix_str, add_special_tokens=False)
        suffix_len = len(suffix_ids)

        bad_indices = []
        for i in range(batch_size):
            input_ids = batch_input_ids[i]
            attn_mask = batch_attention_mask[i]
            pos_resp_tok = pos_start_resp_batch[i][-1] + 1
            pos_gt = pos_gt_batch[i]

            if not pos_gt:
                raise ValueError("Failed to locate ground truth box.")

            # 原始boxed的位置（包含前缀和后缀）
            boxed_start, boxed_end = pos_gt[0], pos_gt[-1]
            
            # # 计算实际GT内容的位置（排除\boxed{}部分）
            gt_start = boxed_start + prefix_len
            gt_end = boxed_end - suffix_len

           
            # # 验证GT位置的有效性  ####### TODO:这里会报错
            # if gt_start > gt_end:
            #     raise ValueError(f"GT position error in sample {i}: start ({gt_start}) > end ({gt_end})")
            if not pos_gt:
                print(f"[WARN] Failed to locate ground truth box for sample {i}, masking as all zeros.")
                bad_indices.append(i)
                gt_start, gt_end = None, None
            else:
                boxed_start, boxed_end = pos_gt[0], pos_gt[-1]
                gt_start = boxed_start + prefix_len
                gt_end = boxed_end - suffix_len

                if gt_start > gt_end:
                    print(f"[WARN] GT position error in sample {i}: start ({gt_start}) > end ({gt_end}), masking as all zeros.")
                    bad_indices.append(i)
                    gt_start, gt_end = None, None

            prompts = input_ids[:pos_resp_tok]
            responses = input_ids[pos_resp_tok:]

            left_pad_tuple = (self.config.data.max_prompt_length  - prompts.shape[0], 0)
            right_pad_tuple = (0, self.config.data.max_response_length - responses.shape[0])

            # Truncate / pad
            prompts = F.pad(prompts, left_pad_tuple,'constant', value=self.tokenizer.pad_token_id)
            responses =F.pad(responses, right_pad_tuple, 'constant', self.tokenizer.pad_token_id)

            full_input_ids = torch.cat([prompts, responses], dim=0)
            full_attention_mask = F.pad(attn_mask, right_pad_tuple, 'constant', 0)
            full_attention_mask = F.pad(full_attention_mask, left_pad_tuple, 'constant', 0)
            # position_ids = compute_position_id_with_mask(full_attention_mask.unsqueeze(0)).squeeze(0)
            position_ids = compute_position_id_with_mask(F.pad(attn_mask, right_pad_tuple, 'constant', 1))
            position_ids = F.pad(position_ids, left_pad_tuple, 'constant', 0)

            # 计算 ground_truth_mask（仅包含实际答案部分）
            ground_truth_mask = torch.zeros_like(responses)
            if gt_start is not None and gt_end is not None:
                gt_relative_start = max(0, gt_start - pos_resp_tok)
                gt_relative_end = min(len(ground_truth_mask) - 1, gt_end - pos_resp_tok)
                ground_truth_mask[gt_relative_start:gt_relative_end + 1] = 1

            # ##############debug########################
            # def clean_decoded(text):
            #     """清理特殊符号，便于阅读"""
            #     text = replace_left_and_right_str(text, pad_token_str)
            #     text = text.replace(eos_token_str, "").strip()
            #     return text

            # prompt_text = clean_decoded(self.tokenizer.decode(prompts, skip_special_tokens=False))
            # response_text = clean_decoded(self.tokenizer.decode(responses, skip_special_tokens=False))
            # full_text_decoded = clean_decoded(self.tokenizer.decode(full_input_ids, skip_special_tokens=False))
            # gt_mask_positions = torch.where(ground_truth_mask == 1)[0].tolist()
            
            # # 获取当前样本的GT
            # current_gt = ground_truth_batch[i].strip()
            # # 解码GT对应的token
            # gt_tokens = input_ids[gt_start:gt_end+1]
            # gt_decoded = clean_decoded(self.tokenizer.decode(gt_tokens, skip_special_tokens=False))

            # # 打印最终结果（包含GT检查）
            # # print(f"\n===== 样本 {i} 最终结果 =====")
            # # print(f"\n【full_input_ids】(长度: {full_input_ids.shape[0]})\n{full_text_decoded}")
            # # print(f"【原始GT】: {current_gt}")
            # # print(f"【解码GT】: {gt_decoded}")
            # # print(f"【分割点验证】: response 从 token {pos_resp_tok} 开始")
            # # print(f"【完整boxed位置】: 绝对位置 {boxed_start}-{boxed_end} (包含\\boxed{{}})")
            # # print(f"【GT实际位置】: 绝对位置 {gt_start}-{gt_end} (仅答案部分)")
            # # print(f"【GT相对位置】: 相对 response 位置 {gt_relative_start}-{gt_relative_end}")
            # # print(f"【ground_truth_mask 有效位置】: {gt_mask_positions}")
            # # print(f"【attention_mask 有效长度】: {torch.sum(full_attention_mask).item()}")
            # # print("=====================================")
            #############debug########################
            # Append to result
            results[f'prompts{suffix}'].append(prompts)
            results[f'responses{suffix}'].append(responses)
            results[f'input_ids{suffix}'].append(full_input_ids)
            results[f'attention_mask{suffix}'].append(full_attention_mask)
            results[f'position_ids{suffix}'].append(position_ids)
            results[f'ground_truth_mask{suffix}'].append(ground_truth_mask)

        for k in results:
            results[k] = torch.stack(results[k])
        return results
    
    def batch_locate_substring_tokens(self, full_strings, substrings, ignore_end_text=None):
        """
        Locates the token IDs and positions corresponding to a substring in a full string.
        Args:
            full_string (List[str]): The full string to tokenize.
            substring (List[str]): The substring to locate in the full string.
            tokenizer_name (List[str]): The name of the tokenizer to use (default is "gpt2").
        """
        # Tokenize the full string and get byte-level offsets
        batch_encodings = self.tokenizer(full_strings, return_offsets_mapping=True, add_special_tokens=False)
        batch_offsets = batch_encodings["offset_mapping"]  # List of (start, end) byte positions for each token
        # Find the byte-level start and end positions of the substring in the full string
        batch_matching_token_indices = []
        for string_idx in range(len(full_strings)):
            full_string = full_strings[string_idx]
            if isinstance(substrings, str):
                # print(f"full_string: {full_string},substrings:{substrings} ")
                substring = substrings
            else:
                substring = substrings[string_idx]
            offsets = batch_offsets[string_idx]
            if ignore_end_text is not None:
                assert full_string.endswith(
                    ignore_end_text), f"{full_string=} given but {ignore_end_text=} not in the end of the full string"
                sub_start = full_string[:-len(ignore_end_text)].rfind(substring)
            else:
                sub_start = full_string.rfind(substring)
            if sub_start == -1:
                print(f"{full_string=}")
                raise ValueError(f"Substring `{substring}` not found in the full string.")
            sub_end = sub_start + len(substring)
            # Locate the tokens that overlap with the substring's byte range
            matching_token_indices = [
                i for i, (start, end) in enumerate(offsets)
                if start < sub_end and end > sub_start
            ]
            batch_matching_token_indices.append(matching_token_indices)
        return batch_matching_token_indices


    def _log_step_details(self,
                        global_step: int,
                        step_values: Optional[list[list[float]]],
                        cut_counts: Optional[list[list[int]]],
                        rewards: torch.Tensor,
                        entropies: torch.Tensor,
                        batch,
                        log_dir: str = "training_step_logs"):
        """
        Logs detailed information for each sample in the batch to a step-specific JSON file.
        Stores effective (unpadded) token IDs for prompts and responses.
        Args:
            global_step: Step number.
            step_values: Optional list of step-level scalar values (e.g., from GRPO).
            cut_counts: Optional list of cut counts or related per-token info.
            rewards: Tensor of shape (bs,) — summed reward per sample.
            entropies: Tensor of shape (bs, seq_len) — token-wise entropy values.
            batch: A DataProto object containing 'prompts', 'responses', and 'attention_mask'.
            log_dir: Directory to save the logs.
        """
        os.makedirs(log_dir, exist_ok=True)

        # Move tensors to CPU and convert to Python types
        rewards_list = rewards.cpu().tolist()
        entropies_list = entropies.cpu().tolist()

        all_prompts = batch.batch['prompts']
        all_responses = batch.batch['responses']
        attention_mask = batch.batch['attention_mask']

        batch_size = all_prompts.size(0)
        resp_len = all_responses.size(1)

        log_data = []
        for i in range(batch_size):
            prompt_mask_i = attention_mask[i, :-resp_len]
            valid_prompt_len = int(prompt_mask_i.sum().item())
            valid_prompt_ids = all_prompts[i, -valid_prompt_len:].cpu().tolist()

            response_mask_i = attention_mask[i, -resp_len:]
            valid_response_len = int(response_mask_i.sum().item())
            valid_response_ids = all_responses[i, :valid_response_len].cpu().tolist()

            valid_entropy = entropies_list[i][:valid_response_len]

            sample_data = {
                "step-Level_values": step_values[i] if step_values is not None else None,
                "cut_counts": cut_counts[i] if cut_counts is not None else None,
                "correct_wrong_reward": rewards_list[i],
                "entropy_per_token": valid_entropy,
                "prompt_ids": valid_prompt_ids,
                "response_ids": valid_response_ids
            }

            log_data.append(sample_data)

        file_path = os.path.join(log_dir, f"step_{global_step}.json")
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(log_data, f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"Error writing log file for step {global_step}: {e}")
        

def replace_left_and_right_str(text, left_str):
    while text.startswith(left_str):
        text = text[len(left_str):]
    while text.endswith(left_str):
        text = text[:-len(left_str)]
    return text

def extract_boxed_expr(s):
    """从字符串中提取第一个合法的 \boxed{...} 表达式，返回完整字符串和内容"""
    idx = s.find(r'\boxed{')
    if idx == -1:
        return None, None
    i = idx + len(r'\boxed{')
    stack = 1
    content = ''
    while i < len(s):
        if s[i] == '{':
            stack += 1
            content += s[i]
        elif s[i] == '}':
            stack -= 1
            if stack == 0:
                break
            content += s[i]
        else:
            content += s[i]
        i += 1
    if stack == 0:
        full = r'\boxed{' + content + '}'
        return full, content
    return None, None

def extract_answer_expr(s):
    """从字符串中提取第一个 <answer>...</answer> 表达式，返回完整字符串和内容"""
    start_tag = '<answer>'
    end_tag = '</answer>'
    start_idx = s.find(start_tag)
    if start_idx == -1:
        return None, None
    
    content_start = start_idx + len(start_tag)
    end_idx = s.find(end_tag, content_start)
    
    if end_idx == -1:
        return None, None
    
    content = s[content_start:end_idx]
    full = start_tag + content + end_tag
    return full, content

def find_subsequence(tokens, subseq):
    """从token列表中查找子序列位置"""
    for i in range(len(tokens) - len(subseq) + 1):
        if tokens[i:i+len(subseq)] == subseq:
            return i, i + len(subseq) - 1
    return None, None


import swanlab
import numpy as np
from collections import Counter

def log_response_length_hist_to_swanlab(batch: DataProto, bin_size: int = 100):
    """
    Logs a response length histogram to SwanLab using ECharts Bar, with binned x-axis.
    Args:
        batch: DataProto containing 'responses' and 'attention_mask'.
        bin_size: The size of each length bin (e.g. 5 means [16–20], [21–25], ...).
    """
    # 获取每个 response 的实际长度（不含 padding）
    response_length = batch.batch["responses"].shape[-1]
    response_mask = batch.batch["attention_mask"][:, -response_length:]
    lengths = response_mask.sum(-1).detach().cpu().int().numpy()  # shape: (bsz,)

    # 计算最大值和最小值
    max_len = lengths.max()
    min_len = lengths.min()

    # 创建 bin 的左边界
    bin_edges = list(range(min_len, max_len + bin_size, bin_size))  # e.g. [16, 21, 26, 31]

    # 统计每个 bin 中的数量
    hist, _ = np.histogram(lengths, bins=bin_edges)

    # 构造 x 轴标签，如 ["16–20", "21–25", ...]
    x = [f"{start}–{start + bin_size - 1}" for start in bin_edges[:-1]]
    y = hist.tolist()

    # 画图
    bar = swanlab.echarts.Bar()
    bar.add_xaxis(x)
    bar.add_yaxis("Count", y)
    swanlab.log({"ResponseLengthDistribution": bar})