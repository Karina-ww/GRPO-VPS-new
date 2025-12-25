#!/bin/bash
set -xeuo pipefail

echo "== Current working directory =="
pwd

###############################################
# 1. Load conda
###############################################
source ~/.bashrc
conda activate RLPR

###############################################
# 2. Enter project directory
###############################################
cd /jiangwenhao/wengtengjin/grpo-vps
echo "== Now in project directory =="
pwd

###############################################
# 3. Run your existing GRPO script
###############################################
bash examples/grpo_1B_gm.sh

echo "== Training job finished =="
