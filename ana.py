# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# Parse token_level_scores and STEP-Level Value from a log, classify by token, and compute class-wise means.

# Usage:
#     python parse_step_values.py /path/to/7Binstru_step_grpo.log \
#         --out-dir ./outputs

# Optional:
#     --plot           # 若需要，顺带画柱状图（默认不画）
#     --encoding utf-8 # 指定文件编码
# """
# import os
# import re
# import ast
# import json
# import argparse
# from typing import List, Tuple, Optional
# import numpy as np
# import pandas as pd

# def strip_ansi(text: str) -> str:
#     # 去掉 ANSI 颜色码
#     text = re.sub(r"\x1b\[[0-9;]*m", "", text)
#     return text

# def strip_runner_prefixes(text: str) -> str:
#     # 去掉类似 "(TaskRunner pid=2754158)" 的前缀
#     text = re.sub(r"\(TaskRunner pid=\d+\)", "", text)
#     return text

# def extract_token_tensors(clean_text: str) -> List[List[int]]:
#     """
#     找到每个 "*** token_level_scores ***" 段落里的 tensor([...])，返回 0/1 int 列表
#     """
#     tensors = []
#     # 先把所有 "*** token_level_scores ***" 出现的位置找出来
#     for m in re.finditer(r"\*{3}\s*token_level_scores\s*\*{3}", clean_text):
#         start = m.end()
#         # 从该位置向后找第一个 "tensor([ ... ])"
#         tm = re.search(r"tensor\(\s*\[(.*?)\]\s*\)", clean_text[start:], re.DOTALL)
#         if tm:
#             numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", tm.group(1))
#             arr = [int(round(float(x))) for x in numbers]
#             if arr:
#                 tensors.append(arr)
#     return tensors

# def extract_step_values(clean_text: str) -> List[List[List[float]]]:
#     """
#     找到每个 "*** STEP-Level Value:" 后面的 [[...],[...],...] 嵌套列表
#     """
#     blocks = []
#     for m in re.finditer(r"\*{3}\s*STEP-Level Value\s*:\s*(\[\s*\[.*?\]\s*\])", clean_text, re.DOTALL):
#         nested = m.group(1)
#         try:
#             parsed = ast.literal_eval(nested)
#             # 统一为 float
#             cleaned = [[float(x) for x in row] for row in parsed if isinstance(row, (list, tuple))]
#             if cleaned:
#                 blocks.append(cleaned)
#         except Exception:
#             # 跳过无法解析的块
#             continue
#     return blocks

# def align_and_aggregate(
#     token_blocks: List[List[int]],
#     step_blocks: List[List[List[float]]]
# ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, int]:
#     """
#     将 token 序列与 STEP 向量按索引对齐（按块、再按元素位对齐）。
#     返回：
#         mean0, mean1: 两类（token=0/1）的均值向量（np.ndarray 或 None）
#         n0, n1: 两类样本数量
#     """
#     sum0 = None
#     sum1 = None
#     n0 = 0
#     n1 = 0
#     n_blocks = min(len(token_blocks), len(step_blocks))
#     for b in range(n_blocks):
#         tokens = token_blocks[b]
#         steps = step_blocks[b]
#         m = min(len(tokens), len(steps))
#         for i in range(m):
#             vec = np.asarray(steps[i], dtype=float)
#             if sum0 is None:
#                 sum0 = np.zeros_like(vec, dtype=float)
#                 sum1 = np.zeros_like(vec, dtype=float)
#             if tokens[i] == 1:
#                 sum1 += vec
#                 n1 += 1
#             else:
#                 sum0 += vec
#                 n0 += 1
#     mean0 = sum0 / n0 if (sum0 is not None and n0 > 0) else None
#     mean1 = sum1 / n1 if (sum1 is not None and n1 > 0) else None
#     return mean0, mean1, n0, n1

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("log_path", type=str,default="/data/work_backup/jingyiwang/StepReward/7Binstru_step_grpo.log", help="日志文件路径，例如 /data/work_backup/.../7Binstru_step_grpo.log")
#     parser.add_argument("--out-dir", type=str, default="./outputs", help="结果输出目录（默认 ./outputs）")
#     parser.add_argument("--encoding", type=str, default="utf-8", help="日志编码（默认 utf-8）")
#     parser.add_argument("--plot", action="store_true", help="可选：顺带画柱状图（默认不画）")
#     args = parser.parse_args()

#     if not os.path.exists(args.log_path):
#         raise FileNotFoundError(f"日志不存在：{args.log_path}")

#     os.makedirs(args.out_dir, exist_ok=True)

#     # 读取 & 清洗
#     with open(args.log_path, "r", encoding=args.encoding, errors="ignore") as f:
#         raw = f.read()
#     clean = strip_ansi(raw)
#     clean = strip_runner_prefixes(clean)

#     # 提取
#     token_blocks = extract_token_tensors(clean)
#     step_blocks = extract_step_values(clean)
#     # print(token_blocks,len(token_blocks))
#     # print(step_blocks,len(step_blocks))



#     # 导出原始提取结果（便于排查）
#     with open(os.path.join(args.out_dir, "token_level_scores.json"), "w", encoding="utf-8") as f:
#         json.dump(token_blocks, f, ensure_ascii=False, indent=2)
#     with open(os.path.join(args.out_dir, "step_level_values.json"), "w", encoding="utf-8") as f:
#         json.dump(step_blocks, f, ensure_ascii=False, indent=2)

#     # 对齐 & 聚合
#     mean0, mean1, n0, n1 = align_and_aggregate(token_blocks, step_blocks)

#     # 输出均值结果
#     rows = []
#     labels = None
#     if mean0 is not None:
#         labels = [f"Dim_{i+1}" for i in range(len(mean0))]
#         rows.append({"Class": "token=0", **{labels[i]: float(mean0[i]) for i in range(len(mean0))}, "Count": n0})
#     if mean1 is not None:
#         if labels is None:
#             labels = [f"Dim_{i+1}" for i in range(len(mean1))]
#         rows.append({"Class": "token=1", **{labels[i]: float(mean1[i]) for i in range(len(mean1))}, "Count": n1})

#     df = pd.DataFrame(rows)
#     out_csv = os.path.join(args.out_dir, "step_level_means_by_token.csv")
#     df.to_csv(out_csv, index=False, encoding="utf-8")
#     print(f"[OK] 导出均值结果: {out_csv}")

#     # 也存一份 JSON
#     out_json = os.path.join(args.out_dir, "step_level_means_by_token.json")
#     with open(out_json, "w", encoding="utf-8") as f:
#         json.dump(rows, f, ensure_ascii=False, indent=2)
#     print(f"[OK] 导出均值结果（JSON）: {out_json}")

#     # 可选画图
#     if args.plot and (mean0 is not None or mean1 is not None):
#         try:
#             import matplotlib.pyplot as plt
#             import numpy as np
#             k = len(mean0) if mean0 is not None else len(mean1)
#             idx = np.arange(k)
#             width = 0.35
#             plt.figure()
#             if mean0 is not None:
#                 plt.bar(idx - width/2, mean0, width, label="token=0")
#             if mean1 is not None:
#                 plt.bar(idx + width/2, mean1, width, label="token=1")
#             plt.xticks(idx, [f"Dim {i+1}" for i in range(k)], rotation=0)
#             plt.title("STEP-Level Value means by token (0 vs 1)")
#             plt.xlabel("STEP-Level dimensions")
#             plt.ylabel("Mean value")
#             plt.legend()
#             plt.tight_layout()
#             out_png = os.path.join(args.out_dir, "step_level_means_by_token.png")
#             plt.savefig(out_png, dpi=200)
#             print(f"[OK] 导出柱状图: {out_png}")
#         except Exception as e:
#             print(f"[WARN] 画图失败：{e}")

# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Parse token_level_scores and STEP-Level Value from a log,
classify by token within each block, and compute block-wise means.

Usage:
    python parse_step_values_blocks.py /path/to/7Binstru_step_grpo.log \
        --out-dir ./outputs --plot
"""
import os
import re
import ast
import json
import argparse
from typing import List
import numpy as np
import pandas as pd

def strip_ansi(text: str) -> str:
    # 去掉 ANSI 颜色码
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return text

def strip_runner_prefixes(text: str) -> str:
    # 去掉 "(TaskRunner pid=...)" 之类前缀
    text = re.sub(r"\(TaskRunner pid=\d+\)", "", text)
    return text

def extract_token_tensors(clean_text: str) -> List[List[int]]:
    """
    找到每个 "*** token_level_scores ***" 段落里的 tensor([...])
    返回 0/1 int 列表的列表
    """
    tensors = []
    for m in re.finditer(r"\*{3}\s*token_level_scores\s*\*{3}", clean_text):
        start = m.end()
        tm = re.search(r"tensor\(\s*\[(.*?)\]\s*\)", clean_text[start:], re.DOTALL)
        if tm:
            numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", tm.group(1))
            arr = [int(round(float(x))) for x in numbers]
            if arr:
                tensors.append(arr)
    return tensors

def extract_step_values(clean_text: str) -> List[List[List[float]]]:
    """
    找到每个 "*** STEP-Level Value:" 后面的 [[...],[...],...]
    """
    blocks = []
    for m in re.finditer(r"\*{3}\s*STEP-Level Value\s*:\s*(\[\s*\[.*?\]\s*\])", clean_text, re.DOTALL):
        nested = m.group(1)
        try:
            parsed = ast.literal_eval(nested)
            cleaned = [[float(x) for x in row] for row in parsed if isinstance(row, (list, tuple))]
            if cleaned:
                blocks.append(cleaned)
        except Exception:
            continue
    return blocks

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log_path", type=str, help="日志文件路径")
    parser.add_argument("--out-dir", type=str, default="./outputs", help="结果输出目录（默认 ./outputs）")
    parser.add_argument("--encoding", type=str, default="utf-8", help="日志编码（默认 utf-8）")
    parser.add_argument("--plot", action="store_true", help="生成每个 block 的均值柱状图")
    args = parser.parse_args()

    if not os.path.exists(args.log_path):
        raise FileNotFoundError(f"日志不存在：{args.log_path}")
    os.makedirs(args.out_dir, exist_ok=True)

    # 读取并清洗
    with open(args.log_path, "r", encoding=args.encoding, errors="ignore") as f:
        raw = f.read()
    clean = strip_ansi(raw)
    clean = strip_runner_prefixes(clean)

    # 提取
    token_blocks = extract_token_tensors(clean)
    step_blocks = extract_step_values(clean)

    if not token_blocks:
        print("未找到 token_level_scores")
    if not step_blocks:
        print("未找到 STEP-Level Value")

    # 导出原始数据
    with open(os.path.join(args.out_dir, "token_level_scores.json"), "w", encoding="utf-8") as f:
        json.dump(token_blocks, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "step_level_values.json"), "w", encoding="utf-8") as f:
        json.dump(step_blocks, f, ensure_ascii=False, indent=2)

    # 每个 block 单独计算均值
    results = []
    n_blocks = min(len(token_blocks), len(step_blocks))
    for b in range(n_blocks):
        tokens = token_blocks[b]
        steps = step_blocks[b]
        m = min(len(tokens), len(steps))
        sum0, sum1 = None, None
        n0, n1 = 0, 0
        for i in range(m):
            vec = np.asarray(steps[i], dtype=float)
            if sum0 is None:
                sum0 = np.zeros_like(vec, dtype=float)
                sum1 = np.zeros_like(vec, dtype=float)
            if tokens[i] == 1:
                sum1 += vec
                n1 += 1
            else:
                sum0 += vec
                n0 += 1
        mean0 = sum0 / n0 if n0 > 0 else None
        mean1 = sum1 / n1 if n1 > 0 else None
        results.append({
            "block": b + 1,
            "mean0": mean0.tolist() if mean0 is not None else None,
            "mean1": mean1.tolist() if mean1 is not None else None,
            "n0": n0,
            "n1": n1
        })

    # 保存均值结果
    out_json = os.path.join(args.out_dir, "block_means.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[OK] 保存每个 block 均值到 {out_json}")

    # 可选画图
        # 可选画图
    if args.plot and results:
        import matplotlib.pyplot as plt
        for res in results:
            b = res["block"]
            mean0 = np.array(res["mean0"]) if res["mean0"] is not None else None
            mean1 = np.array(res["mean1"]) if res["mean1"] is not None else None
            n0 = res["n0"]
            n1 = res["n1"]

            k = len(mean0) if mean0 is not None else len(mean1)
            x = np.arange(k)
            width = 0.35
            plt.figure(figsize=(10, 5))
            if mean0 is not None:
                bars0 = plt.bar(x - width/2, mean0, width, label=f"token=0 (n={n0})")
                # 在每个柱子顶部标数量
                for bar in bars0:
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{n0}", 
                             ha='center', va='bottom', fontsize=8, rotation=0)
            if mean1 is not None:
                bars1 = plt.bar(x + width/2, mean1, width, label=f"token=1 (n={n1})")
                for bar in bars1:
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), f"{n1}", 
                             ha='center', va='bottom', fontsize=8, rotation=0)

            plt.xticks(x, [f"Dim {i+1}" for i in range(k)], rotation=0)
            plt.title(f"Block {b} STEP-Level Value means")
            plt.xlabel("STEP-Level dimensions")
            plt.ylabel("Mean value")
            plt.legend()
            plt.tight_layout()
            out_png = os.path.join(args.out_dir, f"block_{b}_means.png")
            plt.savefig(out_png, dpi=200)
            plt.close()
        print(f"[OK] 导出 {n_blocks} 张 block 均值柱状图到 {args.out_dir}")

if __name__ == "__main__":
    main()