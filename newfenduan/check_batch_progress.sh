#!/bin/bash
# 检查批量处理进度

LABELS_DIR="/home/lh/chaoyang/opendataset/all/labels"
OUT_DIR="/home/lh/chaoyang/opendataset/all/segments_batch"
POST_DIR="/home/lh/chaoyang/opendataset/all/segments_post_batch"

total_files=$(find "$LABELS_DIR" -name "*.nii.gz" -type f | wc -l)
segmented_files=$(find "$OUT_DIR" -name "*_labels.nii.gz" -type f 2>/dev/null | wc -l)
postprocessed_files=$(find "$POST_DIR" -name "*_labels_post_local.nii.gz" -type f 2>/dev/null | wc -l)

echo "=========================================="
echo "批量处理进度监控"
echo "=========================================="
echo "总文件数: $total_files"
echo "已完成分段: $segmented_files ($(echo "scale=1; $segmented_files * 100 / $total_files" | bc)%)"
echo "已完成后处理: $postprocessed_files ($(echo "scale=1; $postprocessed_files * 100 / $total_files" | bc)%)"
echo ""

# 检查是否有正在运行的进程
if pgrep -f "segment_vessels.py" > /dev/null; then
    echo "🔄 分段进程正在运行..."
    ps aux | grep "segment_vessels.py" | grep -v grep | head -1 | awk '{print "   CPU: " $3 "%, 内存: " $4 "%"}'
fi

if pgrep -f "postprocess_labels.py" > /dev/null; then
    echo "🔄 后处理进程正在运行..."
    ps aux | grep "postprocess_labels.py" | grep -v grep | head -1 | awk '{print "   CPU: " $3 "%, 内存: " $4 "%"}'
fi

echo ""
echo "最近完成的文件:"
ls -t "$OUT_DIR"/*_labels.nii.gz 2>/dev/null | head -3 | xargs -I {} basename {} | sed 's/_labels.nii.gz//' | sed 's/^/  - /'

echo ""
echo "最近完成后处理的文件:"
ls -t "$POST_DIR"/*_labels_post_local.nii.gz 2>/dev/null | head -3 | xargs -I {} basename {} | sed 's/_labels_post_local.nii.gz//' | sed 's/^/  - /'

