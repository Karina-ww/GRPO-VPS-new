#!/bin/bash
set -xeuo pipefail

echo "== Current working directory =="
pwd

###############################################
# 1. Load conda
###############################################
source /opt/conda/etc/profile.d/conda.sh
conda activate RLPR

###############################################
# 2. Enter your project directory
###############################################
cd /jiangwenhao/wengtengjin/grpo-vps
echo "== Now in project directory =="
pwd

###############################################
# 3. Run your existing GRPO script
###############################################
bash examples/ppo_step_gm_directadd.sh
echo "== Training job finished =="
