find data/vps/training_step_logs_DrGRPO-qwenMath-1B-cluster -maxdepth 1 -type f -name "step_*.json" | \
while read -r file; do
    # 提取文件名中的数字部分（如从step_31.json中提取31）
    num=$(echo "$file" | sed -n 's/.*step_\([0-9]*\)\.json/\1/p')
    # 判断数字是否大于30且不能被5整除
    if [ -n "$num" ] && [ "$num" -gt 30 ] && [ $((num % 5)) -ne 0 ]; then
        echo "删除文件: $file"  # 预览要删除的文件，确认无误后可删除此句
        rm -f "$file"  # 确认无误后取消注释此行执行删除
    fi
done