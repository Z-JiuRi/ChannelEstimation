export PYTHONPATH=$PYTHONPATH:$(pwd)

# 1. 设置可见的 GPU (例如使用 0,1,2,3 四张卡)
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 2. 使用 accelerate launch 启动
# --multi_gpu: 启用多卡
# --num_processes: 进程数 (通常等于卡数)
# --mixed_precision: 混合精度 (fp16)
accelerate launch --multi_gpu --mixed_precision=fp16 --num_processes=4 main.py