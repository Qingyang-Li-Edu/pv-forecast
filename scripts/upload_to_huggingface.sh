#!/usr/bin/env bash
# 把大文件上传到 HuggingFace 私有仓库。
#
# 前置：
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
hf repo create "${DATA_REPO}"  --repo-type dataset --private -y || true
hf repo create "${MODEL_REPO}" --repo-type model   --private -y || true

echo "==> 上传 data/（约 11GB，可断点续传）"
hf upload-large-folder "${DATA_REPO}" data/ --repo-type dataset

echo "==> 上传模型权重与预测记录（约 250MB）"
# 只传 Git 里排除掉的那几类大文件，目录结构与仓库保持一致
hf upload "${MODEL_REPO}" "${CANDIDATE_DIR}" "${RUN_ID}" \
    --include "**/*.joblib" "**/prediction_records.*" "**/forecast.parquet"

echo "==> 完成"
echo "    数据集: https://huggingface.co/datasets/${DATA_REPO}"
echo "    模型:   https://huggingface.co/${MODEL_REPO}"
