import torch
import numpy as np
import pandas as pd
from collections import defaultdict
from verl import DataProto
from verl.utils.reward_score import _default_compute_score

# 假设 DataProto 和 compute_score 的定义与您项目中一致
# from verl.data.data_proto import DataProto
# from your_project.rewards import compute_score

class SGRPORewardManager:
    """
    Implements the Serial-Group Decaying-Reward Policy Optimization (S-GRPO) reward logic.
    This manager groups rollouts by their original prompt, sorts them by thought length,
    and applies an exponentially decaying reward for correct answers.
    """

    def __init__(self, tokenizer, num_examine, compute_score=None, reward_fn_key="data_source") -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = _default_compute_score # 使用您项目中的 compute_score 函数
        self.reward_fn_key = reward_fn_key
        print("SGRPORewardManager initialized.")

    def __call__(self, data: 'DataProto', return_dict=False):
        """
        Calculates rewards for a batch of data according to the S-GRPO algorithm.
        """
        # 步骤 1: 使用 pandas DataFrame 方便地对数据进行分组和排序
        # 我们需要 'group_id' 和 'thought_length'，这些信息需要在 fit 循环中添加
        if "group_id" not in data.non_tensor_batch or "thought_length" not in data.non_tensor_batch:
            raise ValueError("Batch data must contain 'group_id' and 'thought_length' for S-GRPO.")
            
        df_data = {
            "original_index": list(range(len(data))),
            "group_id": data.non_tensor_batch["group_id"],
            "thought_length": data.non_tensor_batch["thought_length"],
        }
        df = pd.DataFrame(df_data)

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        
        # 为 extra_info 初始化占位符
        reward_extra_info = defaultdict(lambda: [None] * len(data))

        # 步骤 2: 按 'group_id' 分组并应用衰减奖励逻辑
        for group_id, group_df in df.groupby("group_id"):
            # 按思考长度（thought_length）升序排序
            sorted_group = group_df.sort_values(by="thought_length")
            
            n_correct = 0
            
            for _, row in sorted_group.iterrows():
                original_index = int(row["original_index"])
                data_item = data[original_index]
                
                # 解码并计算分数（与 NaiveRewardManager 类似）
                prompt_ids = data_item.batch["prompts"]
                prompt_length = prompt_ids.shape[-1]
                response_ids = data_item.batch["responses"]
                valid_response_length = int(data_item.batch["attention_mask"][prompt_length:].sum())
                valid_response_ids = response_ids[:valid_response_length]
                response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
                
                ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
                data_source = data_item.non_tensor_batch[self.reward_fn_key]
                extra_info = data_item.non_tensor_batch.get("extra_info", None)

                score_dict = self.compute_score(
                    data_source=data_source,
                    solution_str=response_str,
                    ground_truth=ground_truth,
                    extra_info=extra_info,
                )

                is_correct = (score_dict["score"] == 1.0)
                
                # 步骤 15-18: 应用动态衰减奖励规则
                if is_correct:
                    n_correct += 1
                    reward = 1.0 / (2**(n_correct - 1))
                else:
                    reward = 0.0
                
                # 将奖励赋给 response 的最后一个 token
                if valid_response_length > 0:
                    reward_tensor[original_index, valid_response_length - 1] = reward
                
                # 存储原始分数和其他信息
                for key, value in score_dict.items():
                    reward_extra_info[key][original_index] = value
                
                # 额外记录S-GRPO计算出的最终奖励值，方便日志分析
                reward_extra_info["sgrpo_reward"][original_index] = reward

        # 将 list 转换为 numpy array 以匹配 DataProto 格式
        final_reward_extra_info = {k: np.array(v) for k, v in reward_extra_info.items()}

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": final_reward_extra_info,
            }
        breakpoint()
        return reward_tensor