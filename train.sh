export PYTHONPATH=$PYTHONPATH:$(pwd)

# 指定 GPU 2
export CUDA_VISIBLE_DEVICES=5

# 显式传入参数：
# --num_processes 1: 单进程
# --mixed_precision fp16: 开启半精度加速 (很关键，对应你代码里的 fp16)
# --num_machines 1: 单机
# --dynamo_backend no: 禁用 dynamo (保持默认即可)
accelerate launch --num_processes 1 \
    --mixed_precision fp16 \
    --num_machines 1 \
    --dynamo_backend no \
    main.py