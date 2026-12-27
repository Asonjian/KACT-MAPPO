#!/bin/sh
script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project_root=$(CDPATH= cd -- "${script_dir}/../../.." && pwd)
export PYTHONPATH="${project_root}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${script_dir}" || exit 1

env="StarCraft2"
map="5m_vs_6m"
algo="rmappo"
exp="check"
seed_max=1

echo "env is ${env}, map is ${map}, algo is ${algo}, exp is ${exp}, max seed is ${seed_max}"
for seed in `seq ${seed_max}`;
do
    echo "seed is ${seed}:"
    CUDA_VISIBLE_DEVICES=0 python ../train/train_smac.py --env_name ${env} --algorithm_name ${algo} --experiment_name ${exp} \
    --map_name ${map} --seed ${seed} --n_training_threads 8 --n_rollout_threads 32 --n_eval_rollout_threads 4 --num_mini_batch 1 --episode_length 400 \
    --num_env_steps 10000000 --ppo_epoch 10 --clip_param 0.05 --use_value_active_masks --use_eval --eval_episodes 32
done
