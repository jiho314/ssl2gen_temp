#!/bin/bash
# Training script for SSLGen
#
# Usage:
#   ./train.sh                          # Single GPU
#   ./train.sh --gpus 4                 # 4 GPUs
#   ./train.sh --gpus 4 --resume        # Resume from last checkpoint
#   ./train.sh --gpus 8 --nodes 2       # Multi-node (run on each node)

set -e

# ============================================================================
# Default configuration
# ============================================================================
CONFIG="configs/train_config.yaml"
EXP_NAME="exp_$(date +%Y%m%d_%H%M%S)"
EXPS_DIR="./exps"

# Training
NUM_GPUS=1
NUM_NODES=1
NODE_RANK=0
MASTER_ADDR="localhost"
MASTER_PORT=29500

# Checkpointing
CKPT_EVERY=10000
LAST_CKPT_EVERY=1000
SAMPLE_EVERY=5000
LOG_EVERY=100

# Overrides
BATCH_SIZE=""
LEARNING_RATE=""
NUM_STEPS=""

# Flags
RESUME_LAST=false
RESUME_FROM=""
NO_WANDB=false
WANDB_PROJECT="sslgen"

# Hardware
NUM_WORKERS=8
SEED=42

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --exp_name)
            EXP_NAME="$2"
            shift 2
            ;;
        --exps_dir)
            EXPS_DIR="$2"
            shift 2
            ;;
        --gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --nodes)
            NUM_NODES="$2"
            shift 2
            ;;
        --node_rank)
            NODE_RANK="$2"
            shift 2
            ;;
        --master_addr)
            MASTER_ADDR="$2"
            shift 2
            ;;
        --master_port)
            MASTER_PORT="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --lr|--learning_rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --num_steps)
            NUM_STEPS="$2"
            shift 2
            ;;
        --ckpt_every)
            CKPT_EVERY="$2"
            shift 2
            ;;
        --last_ckpt_every)
            LAST_CKPT_EVERY="$2"
            shift 2
            ;;
        --sample_every)
            SAMPLE_EVERY="$2"
            shift 2
            ;;
        --log_every)
            LOG_EVERY="$2"
            shift 2
            ;;
        --resume)
            RESUME_LAST=true
            shift
            ;;
        --resume_from)
            RESUME_FROM="$2"
            shift 2
            ;;
        --no_wandb)
            NO_WANDB=true
            shift
            ;;
        --wandb_project)
            WANDB_PROJECT="$2"
            shift 2
            ;;
        --num_workers)
            NUM_WORKERS="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --config PATH         Config file (default: configs/train_config.yaml)"
            echo "  --exp_name NAME       Experiment name (default: exp_YYYYMMDD_HHMMSS)"
            echo "  --exps_dir PATH       Experiments directory (default: ./exps)"
            echo "  --gpus N              Number of GPUs per node (default: 1)"
            echo "  --nodes N             Number of nodes (default: 1)"
            echo "  --node_rank N         Node rank for multi-node (default: 0)"
            echo "  --master_addr ADDR    Master address for multi-node (default: localhost)"
            echo "  --master_port PORT    Master port (default: 29500)"
            echo "  --batch_size N        Per-GPU batch size (override config)"
            echo "  --lr FLOAT            Learning rate (override config)"
            echo "  --num_steps N         Number of training steps (override config)"
            echo "  --ckpt_every N        Save checkpoint every N steps (default: 10000)"
            echo "  --last_ckpt_every N   Save last.ckpt every N steps (default: 1000)"
            echo "  --sample_every N      Sample every N steps (default: 5000)"
            echo "  --log_every N         Log every N steps (default: 100)"
            echo "  --resume              Resume from last.ckpt"
            echo "  --resume_from PATH    Resume from specific checkpoint"
            echo "  --no_wandb            Disable wandb logging"
            echo "  --wandb_project NAME  WandB project name (default: sslgen)"
            echo "  --num_workers N       DataLoader workers per GPU (default: 8)"
            echo "  --seed N              Random seed (default: 42)"
            echo "  -h, --help            Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ============================================================================
# Build command
# ============================================================================
CMD="python train.py"

# Use torchrun for multi-GPU
if [ "$NUM_GPUS" -gt 1 ] || [ "$NUM_NODES" -gt 1 ]; then
    CMD="torchrun"
    CMD="$CMD --nproc_per_node=$NUM_GPUS"

    if [ "$NUM_NODES" -gt 1 ]; then
        CMD="$CMD --nnodes=$NUM_NODES"
        CMD="$CMD --node_rank=$NODE_RANK"
        CMD="$CMD --master_addr=$MASTER_ADDR"
        CMD="$CMD --master_port=$MASTER_PORT"
    fi

    CMD="$CMD train.py"
fi

# Required arguments
CMD="$CMD --config $CONFIG"
CMD="$CMD --exp_name $EXP_NAME"
CMD="$CMD --exps_dir $EXPS_DIR"

# Checkpointing
CMD="$CMD --ckpt_every $CKPT_EVERY"
CMD="$CMD --last_ckpt_every $LAST_CKPT_EVERY"
CMD="$CMD --sample_every $SAMPLE_EVERY"
CMD="$CMD --log_every $LOG_EVERY"

# Hardware
CMD="$CMD --num_workers $NUM_WORKERS"
CMD="$CMD --seed $SEED"

# WandB
CMD="$CMD --wandb_project $WANDB_PROJECT"
if [ "$NO_WANDB" = true ]; then
    CMD="$CMD --no_wandb"
fi

# Optional overrides
if [ -n "$BATCH_SIZE" ]; then
    CMD="$CMD --batch_size $BATCH_SIZE"
fi

if [ -n "$LEARNING_RATE" ]; then
    CMD="$CMD --learning_rate $LEARNING_RATE"
fi

if [ -n "$NUM_STEPS" ]; then
    CMD="$CMD --num_steps $NUM_STEPS"
fi

# Resume
if [ "$RESUME_LAST" = true ]; then
    CMD="$CMD --resume_last"
fi

if [ -n "$RESUME_FROM" ]; then
    CMD="$CMD --resume_from $RESUME_FROM"
fi

# ============================================================================
# Print configuration and run
# ============================================================================
echo "=============================================="
echo "SSLGen Training"
echo "=============================================="
echo "Config:        $CONFIG"
echo "Experiment:    $EXP_NAME"
echo "Output dir:    $EXPS_DIR/$EXP_NAME"
echo ""
echo "GPUs:          $NUM_GPUS"
echo "Nodes:         $NUM_NODES"
if [ "$NUM_NODES" -gt 1 ]; then
    echo "Node rank:     $NODE_RANK"
    echo "Master:        $MASTER_ADDR:$MASTER_PORT"
fi
echo ""
echo "Command:"
echo "$CMD"
echo "=============================================="
echo ""

# Run
exec $CMD
