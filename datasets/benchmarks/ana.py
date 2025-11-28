
import pandas as pd
import os

def analyze_parquet_file(file_path):
    """
    读取Parquet文件并分析其数据结构
    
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
        
        # 显示数据基本信息
        print("\n=== 数据基本信息 ===")
        df.info()
        
        # 显示前5行数据
        print("\n=== 前5行数据 ===")
        print(df.head())
        
        # 显示数据统计摘要
        print("\n=== 数据统计摘要 ===")
        print(df.describe(include='all'))
        
        # 显示列名
        print("\n=== 列名列表 ===")
        print(df.columns.tolist())
        
        # 显示数据形状
        print(f"\n数据形状: 行数={df.shape[0]}, 列数={df.shape[1]}")
        
    except Exception as e:
        print(f"处理文件时发生错误: {str(e)}")

if __name__ == "__main__":
    # 指定Parquet文件路径
    file_path = r"/home/ywxzml3j/ywxzml3juser28/workspace/StepReward-gspo/datasets/benchmarks/olympiad.parquet"
    
    # 分析Parquet文件
    analyze_parquet_file(file_path)
    

