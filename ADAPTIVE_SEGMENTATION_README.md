# 自适应分段功能说明

## 概述

新实现的自适应分段方法(`adaptive`)解决了固定段数 k 的局限性，能够根据 response 长度和难度动态调整段数和位置。

## 核心改进

### 1. 自适应段数
- **旧方法**：固定 k=4 段，无论 response 长短
- **新方法**：段数由 response 长度和高熵点分布自动确定

### 2. 难度感知
- 高熵 token 多 → 段数多（困难问题）
- 高熵 token 少 → 段数少（简单问题）

### 3. GPU 分配问题解决
通过 padding 机制自动处理 `batch_size * n_segments` 不能被 GPU 数整除的情况：

```python
# 自动 padding
pr_batch_padded, pad_size = pad_dataproto_to_divisor(pr_batch, world_size)

# 计算后自动 unpadding
pr_old = unpad_dataproto(pr_old_padded, pad_size=pad_size)
```

## 算法流程

```
输入：entropy_vec [L], top_ratio, min_points_per_seg, min_gap, max_seg_len

1. 找到 top_ratio% 高熵候选点
2. 过滤掉间隔 < min_gap 的点
3. 如果高熵点太少 → 回退到均匀分段
4. 从左到右贪心分段：
   - 每段收集至少 min_points_per_seg 个高熵点
   - 如果段长 > max_seg_len → 强制切分
5. 确保最后一段覆盖到结尾
```

## 配置参数详解

| 参数 | 默认值 | 推荐范围 | 说明 |
|-----|-------|---------|------|
| `step_rule` | `"adaptive"` | `"uniform"` / `"top10"` / `"adaptive"` | 选择分段策略 |
| `adaptive_top_ratio` | `0.05` | `0.03-0.1` | 高熵候选点比例 |
| `min_points_per_seg` | `3` | `2-4` | 每段最少高熵点数（核心参数） |
| `min_seg_len` | `20` | `15-30` | 段最小长度（防止过短） |
| `max_seg_len` | `300` | `200-400` | 段最大长度（强制切分） |
| `step_prob_reward_min_gap` | `16` | `10-50` | 高熵点最小间隔 |

## 使用示例

### 情况 1：4卡 GPU，batch_size=6，avg_segments=5
```
总样本数 = 6 * 5 = 30
30 % 4 = 2 (不能整除)
```
**解决方案**：自动 padding 到 32（下一个 4 的倍数），计算后去除 padding

### 情况 2：8卡 GPU，batch_size=5，avg_segments=7
```
总样本数 = 5 * 7 = 35
35 % 8 = 3 (不能整除)
```
**解决方案**：自动 padding 到 40（下一个 8 的倍数）

## 与现有方法对比

| 特性 | uniform | top10 | adaptive (新) |
|------|---------|-------|---------------|
| 段数 | 固定 k | 固定 k | 自适应 |
| 长度适应 | ❌ | ❌ | ✅ |
| 难度感知 | ❌ | 部分 | ✅ |
| GPU padding | ✅ | ✅ | ✅ |
| 每段难度均衡 | ❌ | ❌ | ✅ |

## 调参建议

### 起点配置（推荐）
```yaml
algorithm:
  step_rule: "adaptive"
  adaptive_top_ratio: 0.05
  min_points_per_seg: 3
  min_seg_len: 20
  max_seg_len: 300
  step_prob_reward_min_gap: 16
```

### 调参方向

**如果段数太多**（每个 sample 平均 >10 段）：
- 增加 `min_points_per_seg`：3 → 4 或 5
- 减少 `adaptive_top_ratio`：0.05 → 0.03
- 增加 `min_seg_len`：20 → 30

**如果段数太少**（每个 sample 平均 <3 段）：
- 减少 `min_points_per_seg`：3 → 2
- 增加 `adaptive_top_ratio`：0.05 → 0.08
- 减少 `max_seg_len`：300 → 200

**如果经常回退到均匀分段**（日志中看到）：
- 增加 `adaptive_top_ratio`：0.05 → 0.1
- 减少 `min_gap`：16 → 10

## 监控指标

训练时可观察以下指标（通过日志文件）：
```json
{
  "step-Level_values": [0.12, 0.45, 0.78, 0.92],  // 4个段的值
  "cut_counts": [0, 45, 123, 187, 255],            // 5个切分点（含首尾）
  "correct_wrong_reward": 0.85
}
```

- `len(cut_counts) - 1` = 段数
- 如果所有样本段数都相同 → 可能需要更灵活的配置
- 如果段数差异很大(std > mean) → 配置合理，成功自适应

## 常见问题

**Q: 为什么有时候段数少于 min_points_per_seg？**
A: 当 response 太短或高熵点太少时，会自动回退到均匀分段

**Q: padding 会影响训练效果吗？**
A: 不会。padding 仅用于 GPU 分配，计算完成后立即去除

**Q: 如何知道自己的配置是否合理？**
A: 查看 `training_step_logs_*/step_*.json`，观察 cut_counts 的分布

## 代码位置

- 核心实现：`verl/trainer/ppo/ray_trainer.py`
  - `_adaptive_segment_by_entropy_density()` 方法（新增）
  - `compute_step_prob_rewards()` 方法（修改，添加 padding）
  
- 配置示例：`adaptive_segmentation_config_example.yaml`
