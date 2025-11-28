import pandas as pd
import os

def modify_parquet_file(file_path):
    """
    读取Parquet文件，执行两项修改：
    1. 将data_source列的所有值改为'EVAL'
    2. 修改reward_model列的结构，整合prompt列内容
    然后保存修改后的文件
    
    参数:
    file_path (str): Parquet文件的路径
    """
    try:
        # 检查文件是否存在
        if not os.path.exists(file_path):
            print(f"错误: 文件不存在 - {file_path}")
            return
        
        # 读取Parquet文件
        print(f"正在读取文件: {file_path}")
        df = pd.read_parquet(file_path)
        
        # 检查所有必要的列是否存在
        required_columns = ['data_source', 'reward_model', 'prompt']
        for col in required_columns:
            if col not in df.columns:
                print(f"错误: 文件中不存在'{col}'列")
                return
        
        # 第一步：修改data_source列的值为'EVAL'
        print("\n=== 处理data_source列 ===")
        print("修改前的data_source值:", df['data_source'].unique())
        df['data_source'] = 'EVAL'
        print("修改后的data_source值:", df['data_source'].unique())
        
        # 第二步：修改reward_model列的结构
        print("\n=== 处理reward_model列 ===")
        print("修改前的reward_model示例:", df['reward_model'].iloc[0] if len(df) > 0 else "无数据")
        
        # 定义函数来转换reward_model结构
        def transform_reward_model(row):
            try:
                # 原reward_model数据
                reward_model = row['reward_model']
                
                # 提取原ground_truth和style
                original_ground_truth = reward_model.get('ground_truth', None)
                original_style = reward_model.get('style', '')
                
                # 创建新的reward_model结构
                new_reward_model = {
                    "ground_truth": {
                        "question": row['prompt'][0]['content'],  # 使用prompt列的值作为question
                        "target": str(original_ground_truth)  # 使用原ground_truth作为target
                    },
                    "style": original_style  # 保持style不变
                }
                return new_reward_model
            except Exception as e:
                print(f"处理行时出错: {str(e)}, 行索引: {row.name}")
                return row['reward_model']  # 出错时返回原始数据
        
        # 应用转换函数到每一行
        df['reward_model'] = df.apply(transform_reward_model, axis=1)
        
        # 显示修改后的reward_model示例
        print("修改后的reward_model示例:", df['reward_model'].iloc[0] if len(df) > 0 else "无数据")
        
        # 保存修改后的文件
        new_file_path = os.path.splitext(file_path)[0] + "_fully_modified.parquet"
        df.to_parquet(new_file_path, index=False)
        print(f"\n修改后的文件已保存至: {new_file_path}")
        
    except Exception as e:
        print(f"处理文件时发生错误: {str(e)}")

if __name__ == "__main__":
    # 指定Parquet文件路径
    file_path = r"/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/datasets/benchmarks/olympiad.parquet"
    
    # 执行修改操作
    modify_parquet_file(file_path)
    