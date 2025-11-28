from transformers import AutoConfig

# 替换为你的模型路径或名称
model_path = "/home/ywxzml3j/ywxzml3juser28/workspace/models/Qwen2.5-Math-7B"

# 加载模型配置
config = AutoConfig.from_pretrained(model_path)

# 查看最大上下文长度
print(f"模型最大上下文长度: {config.max_position_embeddings}")