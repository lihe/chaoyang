#!/bin/bash
# 批量处理 /home/lh/chaoyang/opendataset/all/labels 中的所有文件
# 执行血管分段和后处理

set -e  # 遇到错误立即退出

LABELS_DIR="/home/lh/chaoyang/opendataset/all/labels-2"
OUT_DIR="/home/lh/chaoyang/opendataset/all/segments_batch-2"
POST_DIR="/home/lh/chaoyang/opendataset/all/segments_post_batch-2"

# 创建输出目录
mkdir -p "$OUT_DIR"
mkdir -p "$POST_DIR"

# 激活 conda 环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate centerline_split

# 计数器
total=0
success=0
failed=0

echo "=========================================="
echo "开始批量处理血管分段"
echo "=========================================="
echo "输入目录: $LABELS_DIR"
echo "分段输出目录: $OUT_DIR"
echo "后处理输出目录: $POST_DIR"
echo ""

# 遍历所有 .nii.gz 文件
for input_file in "$LABELS_DIR"/*.nii.gz; do
    if [ ! -f "$input_file" ]; then
        continue
    fi
    
    # 获取文件名（不含路径和扩展名）
    filename=$(basename "$input_file" .nii.gz)
    total=$((total + 1))
    
    echo ""
    echo "=========================================="
    echo "[$total] 处理文件: $filename"
    echo "=========================================="
    
    # 步骤1: 血管分段
    echo "步骤1: 血管分段..."
    if python newfenduan/segment_vessels.py \
        "$input_file" \
        --out-dir "$OUT_DIR" \
        --out-prefix "${filename}" \
        --mask-topk 1 \
        --sigma 0.5 \
        --morph-radius 1 \
        --prune-length-mm 2.5 \
        --junction-cluster-angle 45 \
        --junction-radius-scale 1.2 \
        --geodesic-prefix-length 4 \
        --merge-length-mm 2.5 \
        --leaf-prune-length-mm 1.5 \
        --report \
        --save-centerlines 2>&1 | tail -10; then
        
        # 检查分段输出文件是否存在
        labels_file="$OUT_DIR/${filename}_labels.nii.gz"
        segments_json="$OUT_DIR/${filename}_segments.json"
        
        if [ ! -f "$labels_file" ]; then
            echo "❌ 错误: 分段输出文件不存在: $labels_file"
            failed=$((failed + 1))
            continue
        fi
        
        if [ ! -f "$segments_json" ]; then
            echo "❌ 错误: 分段 JSON 文件不存在: $segments_json"
            failed=$((failed + 1))
            continue
        fi
        
        echo "✅ 血管分段完成"
    else
        echo "❌ 血管分段失败: $filename"
        failed=$((failed + 1))
        continue
    fi
    
    # 步骤2: 后处理
    echo "步骤2: 后处理..."
    post_output="$POST_DIR/${filename}_labels_post_local.nii.gz"
    
    if python newfenduan/postprocess_labels.py \
        "$labels_file" \
        --out "$post_output" \
        --keep-largest-cc \
        --debris-mm3 2.0 \
        --small-mm3 20.0 \
        --adj-min 5 \
        --junction-json "$segments_json" \
        --junction-radius-mm 6.0 \
        --local-small-mm3 15.0 \
        --local-adj-min 5 \
        --local-iters 1 \
        --report 2>&1 | tail -10; then
        
        if [ ! -f "$post_output" ]; then
            echo "❌ 错误: 后处理输出文件不存在: $post_output"
            failed=$((failed + 1))
            continue
        fi
        
        echo "✅ 后处理完成"
        success=$((success + 1))
    else
        echo "❌ 后处理失败: $filename"
        failed=$((failed + 1))
    fi
done

echo ""
echo "=========================================="
echo "批量处理完成"
echo "=========================================="
echo "总文件数: $total"
echo "成功: $success"
echo "失败: $failed"
echo ""
echo "输出目录:"
echo "  分段结果: $OUT_DIR"
echo "  后处理结果: $POST_DIR"
