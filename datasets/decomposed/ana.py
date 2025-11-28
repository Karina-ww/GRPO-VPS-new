# import pandas as pd

# # 读取Parquet文件
# file_path = "/data/work_backup/jingyiwang/RLPR/datasets/decomposed/math/train.parquet"
# df = pd.read_parquet(file_path)

# # 抽取500条数据（如果总数据量不足500条则取全部）
# sample_size = min(500, len(df))
# df_sample = df.sample(n=sample_size, random_state=42)  # random_state确保结果可复现

# # 保存抽取的数据（保存为Parquet格式，也可根据需要改为CSV等）
# output_path = "/data/work_backup/jingyiwang/RLPR/datasets/decomposed/math/train_sample_500.parquet"
# df_sample.to_parquet(output_path, index=False)

# print(f"成功抽取{len(df_sample)}条数据，保存至：{output_path}")

import pandas as pd

def parquet_to_json(parquet_path, json_path):
    """
    将Parquet文件转换为JSON格式
    
    参数:
    parquet_path: Parquet文件的路径
    json_path: 输出JSON文件的路径
    """
    try:
        # 读取Parquet文件
        df = pd.read_parquet(parquet_path)
        
        # 转换为JSON格式并保存
        # orient='records' 表示每条记录为一个JSON对象
        # lines=True 表示每行一个JSON对象
        df.to_json(json_path, orient='records', lines=True, force_ascii=False)
        
        print(f"成功将Parquet文件转换为JSON：{json_path}")
        print(f"数据包含 {len(df)} 条记录")
        
    except FileNotFoundError:
        print(f"错误：找不到文件 {parquet_path}")
    except Exception as e:
        print(f"转换过程中发生错误：{str(e)}")

if __name__ == "__main__":
    # 输入Parquet文件路径
    parquet_file = "/data/wengtengjin/wtj_works/StepReward/datasets/decomposed/math/train.parquet"
    
    # 输出JSON文件路径（可根据需要修改）
    json_file = "train.json"
    
    # 执行转换
    parquet_to_json(parquet_file, json_file)
