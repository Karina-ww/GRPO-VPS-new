# RLPR Dataset Integration - Quick Start Guide

## ✅ 已完成的集成

### 1. 数据集加载 (`verl/utils/dataset/rl_dataset.py`)
- ✅ 支持 RLPR 数据格式 (`data_source`, `reward_model`, `ground_truth`)
- ✅ 自动提取 `ground_truth` 从 `reward_model.ground_truth`
- ✅ 保留原始 prompt 用于奖励计算
- ✅ 兼容原有数据格式

### 2. 奖励计算 (`verl/utils/reward_score/__init__.py`)
- ✅ 支持 WebInstruct-verified 数据集
- ✅ 自动根据 `data_source` 路由到正确的评分函数
- ✅ 支持格式检查 (R1: `<think>` + `<answer>`, R1_nothink: 仅 `<answer>`)
- ✅ 返回正确性分数和格式分数的组合

### 3. Reward Manager (`verl/workers/reward_manager/naive.py`)
- ✅ 支持 `phase` 参数 ('train' 或 'validation')
- ✅ 支持 `format_mode` 参数 ('R1' 或 'R1_nothink')
- ✅ 兼容 RLPR 和标准数据格式
- ✅ 组合正确性和格式分数 (0.9 * correctness + 0.1 * format)

## 🚀 使用方法

### 数据集路径
```python
dataset_path = "/nfsdata4/wengtengjin/grpo-vps/datasets/rlpr_train_8k.parquet"
```

### 配置示例 (YAML)
```yaml
data:
  train_files: "/nfsdata4/wengtengjin/grpo-vps/datasets/rlpr_train_8k.parquet"
  prompt_key: "prompt"
  train_batch_size: 4
  max_prompt_length: 2048
  shuffle: true
  return_raw_chat: true

reward_model:
  enable: false  # 使用基于规则的奖励
  format_mode: "R1"  # 或 "R1_nothink"

algorithm:
  adv_estimator: "grpo"
```

### Python 代码示例

#### 1. 加载数据集
```python
from transformers import AutoTokenizer
from verl.utils.dataset.rl_dataset import RLHFDataset

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

dataset = RLHFDataset(
    parquet_files=dataset_path,
    tokenizer=tokenizer,
    prompt_key='prompt',
    max_prompt_length=2048,
    filter_prompts=True,
    return_raw_chat=True,
    truncation='error'
)

# 数据集自动包含:
# - data_source: 'WebInstruct-verified'
# - ground_truth: 从 reward_model 提取
# - prompt_text: 完整的 prompt 文本
```

#### 2. 初始化 Reward Manager
```python
from verl.workers.reward_manager.naive import NaiveRewardManager

reward_manager = NaiveRewardManager(
    tokenizer=tokenizer,
    num_examine=2,  # 打印前2个样本
    phase='train',  # 或 'validation'
    format_mode='R1'  # 或 'R1_nothink'
)
```

#### 3. 计算奖励
```python
# 在训练循环中
rewards = reward_manager(data, return_dict=False)
# rewards 是一个 tensor，形状为 (batch_size, response_length)
# 非零值在每个响应的最后一个有效 token 位置
```

### 奖励计算逻辑

对于 `WebInstruct-verified` 数据集:
- **训练阶段**: 使用 `prime_math_train.compute_score`
  - 基于 sympy 的数学表达式等价性判断
  - 支持 LaTeX 格式
  
- **验证阶段**: 使用 `prime_math.compute_score`
  - 更严格的评分标准
  - 可选的 LLM 辅助判断（通过环境变量配置）

### 格式要求

#### R1 模式（默认）
```
<think>
推理过程...
</think>
<answer>
最终答案
</answer>
```

#### R1_nothink 模式
```
<answer>
最终答案
</answer>
```

### 奖励分数组成
```
final_reward = 0.9 * correctness_score + 0.1 * format_score
```

- `correctness_score`: 0.0 或 1.0（答案是否正确）
- `format_score`: 0.0 或 1.0（格式是否正确）

## 📊 数据集信息

```python
# 数据集统计
Total samples: 8000
Data source: WebInstruct-verified (100%)
Columns: data_source, prompt, ability, reward_model, extra_info

# 示例数据
{
    "data_source": "WebInstruct-verified",
    "prompt": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "问题"}
    ],
    "reward_model": {
        "ground_truth": "答案",
        "style": "rule"
    },
    "ability": "Engineering",
    "extra_info": {...}
}
```

## 🧪 测试

### 运行测试脚本
```bash
cd /nfsdata4/wengtengjin/grpo-vps

# 测试数据加载
python test_dataset_loading.py

# 测试端到端流程
python test_end_to_end.py
```

### 验证结果
两个测试都应该显示 "✓ All tests passed!"

## 🔧 环境变量（可选）

```bash
# 如果需要使用 LLM 辅助判断（验证阶段）
export USED_MODEL="no_api"  # 默认，仅使用规则

# 或使用 GPT-4o
# export USED_MODEL="gpt-4o"
# export OPENAI_API_KEY="your_key"
# export OPENAI_API_BASE="https://api.openai.com/v1"

# 或使用本地模型
# export CLIENT_IP="http://127.0.0.1:8001"
```

## 📝 训练命令示例

```bash
python -m verl.trainer.main_ppo \
  --config-name ppo_trainer \
  data.train_files=/nfsdata4/wengtengjin/grpo-vps/datasets/rlpr_train_8k.parquet \
  data.prompt_key=prompt \
  data.max_prompt_length=2048 \
  data.return_raw_chat=true \
  reward_model.enable=false \
  reward_model.format_mode=R1 \
  algorithm.adv_estimator=grpo \
  actor_rollout_ref.model.path=/path/to/your/model \
  trainer.total_epochs=3
```

## 🎯 关键点

1. **数据格式**: 
   - 确保 parquet 文件包含 `data_source`, `prompt`, `reward_model` 字段
   - `reward_model` 应该是 dict，包含 `ground_truth` 和 `style`

2. **奖励计算**: 
   - 自动根据 `data_source` 选择正确的评分函数
   - WebInstruct-verified 使用 prime_math_train (训练) 或 prime_math (验证)

3. **格式检查**: 
   - 根据 prompt 要求设置 `format_mode`
   - R1 模式需要 `<think>` 和 `<answer>` 标签
   - R1_nothink 模式只需要 `<answer>` 标签

4. **兼容性**: 
   - 完全兼容原有的 grpo-vps 代码
   - 支持混合使用 RLPR 和标准格式的数据

## ✨ 优势

- ✅ **零代码修改**: 已有的训练脚本无需修改
- ✅ **自动路由**: 根据 data_source 自动选择正确的评分方法
- ✅ **格式检查**: 自动验证输出格式
- ✅ **灵活配置**: 支持训练/验证不同的评分策略
- ✅ **向后兼容**: 不影响现有功能

## 🐛 故障排除

### 问题: 奖励总是为 0
- 检查模型输出是否包含正确的格式标签
- 验证 `ground_truth` 是否正确提取
- 确认 `data_source` 字段正确

### 问题: 格式分数为 0
- 检查 `format_mode` 设置是否正确
- 确认模型输出包含必要的标签 (`<think>`, `<answer>`)
- 查看 prompt 是否要求特定格式

### 问题: 数据加载失败
- 确认 parquet 文件路径正确
- 检查文件包含所有必需字段
- 运行 `test_dataset_loading.py` 诊断问题

## 📚 相关文件

- 数据集加载: `verl/utils/dataset/rl_dataset.py`
- 奖励计算: `verl/utils/reward_score/__init__.py`
- Reward Manager: `verl/workers/reward_manager/naive.py`
- 测试脚本: `test_dataset_loading.py`, `test_end_to_end.py`

---

**现在你的 grpo-vps 项目已经完全支持 RLPR 的 WebInstruct-verified 数据集！** 🎉
