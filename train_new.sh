#!/bin/bash
export NCCL_P2P_DISABLE="1"
ENTITY="qkrwlgh0314"
PROJECT="ssl2gen"
WANDB_KEY="4ab8d4a0db9aec6c80956ccf58616de15392a463" # "4ab8d4a0db9aec6c8095"

exp_name="0219_debug_cifar10_56"
exps_dir="exps"
config=$exps_dir/$exp_name/config.yaml
torchrun  --nproc_per_node=4 --nnodes=1 train_new.py \
    --wandb_project $PROJECT --wandb_entity $ENTITY --wandb_key $WANDB_KEY \
    --exp_name $exp_name --exps_dir $exps_dir --config $config \
    --ckpt_every 20000 \
    --last_ckpt_every 5000 \
    --sample_every 5000 \
    --log_every 50 \
    --num_workers 4 \
    --seed 42 \
    --sample_at_first \
    # --resume_last \

# sbatch -p base_suma_rtx3090 -q big_qos --gres=gpu:4 train_new.sh
# sbatch -p big_suma_rtx3090 -q big_qos --gres=gpu:4 train_new.sh
# sbatch -p gigabyte_a5000 -q big_qos --gres=gpu:4 train_new.sh
# sbatch -p dell_rtx3090 -q big_qos --gres=gpu:4 train_new.sh
# sbatch -p suma_rtx4090 -q big_qos --gres=gpu:4 train_new.sh
# sbatch -p gigabyte_A6000 -q base_qos --gres=gpu:2 train_new.sh
# sbatch -p base_suma_rtx3090 -q base_qos --gres=gpu:4 train_new.sh
# sbatch -p asus_a5000 -q big_qos --gres=gpu:4 train_new.sh
# sbatch -p big_suma_rtx3090 -q big_qos --gres=gpu:4 train_new.sh