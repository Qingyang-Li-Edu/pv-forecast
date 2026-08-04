#!/usr/bin/env bash
# 把大文件上传到 HuggingFace 私有仓库。
#
# 前置条件：
#   pip install "huggingface_hub[cli]"
#   hf auth login          # 需要一个 WRITE 权限的 token
#
# 用法：
#   HF_USER=<你的HF用户名> ./scripts/upload_to_huggingface.sh
set -euo pipefail

: "${HF_USER:?请设置 HF_USER，例如 HF_USER=your-name ./scripts/upload_to_huggingface.sh}"

RUN_ID="20260730_retrain_v2"
DATA_REPO="${HF_USER}/tianyancloud-solar-data"
MODEL_REPO="${HF_USER}/tianyancloud-solar-models"
CANDIDATE_DIR="outputs/candidates/${RUN_ID}"

cd "$(dirname "$0")/.."

echo "==> 创建仓库（已存在则跳过）"
hf repos create "${DATA_REPO}"  --type dataset --private || true
hf repos create "${MODEL_REPO}" --type model   --private || true

echo "==> 上传 data/（约 11GB，支持断点续传，中断后重跑本脚本即可）"
hf upload-large-folder "${DATA_REPO}" data/ --repo-type dataset --num-workers 8

echo "==> 上传模型权重与预测记录（约 250MB）"
# 只上传 Git 中排除掉的几类大文件，目录结构与代码仓库保持一致。
# --include 是单值选项，多个 glob 必须重复指定，不能用空格分隔。
hf upload "${MODEL_REPO}" "${CANDIDATE_DIR}" "${RUN_ID}" \
    --include "**/*.joblib" \
    --include "**/prediction_records.*" \
    --include "**/forecast.parquet"

echo "==> 完成"
echo "    数据集: https://huggingface.co/datasets/${DATA_REPO}"
echo "    模型:   https://huggingface.co/${MODEL_REPO}"
