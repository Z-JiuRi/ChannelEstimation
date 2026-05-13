
# #################### -- 单卡 -- ####################

# export PYTHONPATH=$PYTHONPATH:$(pwd)

# # 指定 GPU 2
# export CUDA_VISIBLE_DEVICES=0

# # 显式传入参数：
# # --num_processes 1: 单进程
# # --mixed_precision fp16: 开启半精度加速 (很关键，对应你代码里的 fp16)
# # --num_machines 1: 单机
# # --dynamo_backend no: 禁用 dynamo (保持默认即可)
# accelerate launch --num_processes 1 \
#     --mixed_precision fp16 \
#     --num_machines 1 \
#     --dynamo_backend no \
#     main.py


#################### -- 多卡 -- ####################

export PYTHONPATH=$PYTHONPATH:$(pwd)

sudo CUDA_VISIBLE_DEVICES=2,3 /home/hujiacong/zxd/.envs/miniconda3/envs/torch/bin/accelerate \
    launch \
    --multi_gpu \
    --main_process_port 29668 \
    --num_processes 2 \
    --mixed_precision fp16 \
    --num_machines 1 \
    --dynamo_backend no \
    main.py \
    --snr 10 \
    --scen_name base \
    --seed 1337