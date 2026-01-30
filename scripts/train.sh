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


# #################### -- 多卡 -- ####################

# export PYTHONPATH=$PYTHONPATH:$(pwd)

# export CUDA_VISIBLE_DEVICES=4,5

# accelerate launch --multi_gpu \
#     --main_process_port 29668 \
#     --num_processes 2 \
#     --mixed_precision fp16 \
#     --num_machines 1 \
#     --dynamo_backend no \
#     main.py \
#     --snr 0 \
#     --scen_name city_45_stockholm_3p5 \
#     --seed 42


# 1. 设置数据集所在的根目录
DATASET_ROOT="/storage/hujiacong/zxd/datasets/deepmimo/ChannelEstimation/datasets"

# 2. 设置环境变量 (放在循环外即可)
export PYTHONPATH=$PYTHONPATH:$(pwd)
export CUDA_VISIBLE_DEVICES=2,3,4,5

# 检查数据集目录是否存在
if [ ! -d "$DATASET_ROOT" ]; then
    echo "错误: 目录 $DATASET_ROOT 不存在！"
    exit 1
fi

# 3. 开始遍历目录下的一级子文件夹
for folder_path in "$DATASET_ROOT"/*; do
    # 检查是否为目录 (排除文件)
    if [ -d "$folder_path" ]; then
        # 获取文件夹名称 (例如: city_45_stockholm_3p5)
        scen_name=$(basename "$folder_path")
        
        echo "=================================================="
        echo "正在运行场景: $scen_name"
        echo "时间: $(date)"
        echo "=================================================="

        # 如果已经训练了，跳过当前场景
        CHECKPOINT_FILE="exps/lora/0dB/seed42/${scen_name}/best.pth"
        if [ -f "$CHECKPOINT_FILE" ]; then
            echo "场景 $scen_name 已经训练完成 (发现 $CHECKPOINT_FILE)，跳过..."
            continue
        fi
        
        # 4. 执行训练命令
        # 注意：这里引用了变量 $scen_name
        accelerate launch --multi_gpu \
            --main_process_port 29668 \
            --num_processes 4 \
            --mixed_precision fp16 \
            --num_machines 1 \
            --dynamo_backend no \
            main.py \
            --snr 0 \
            --scen_name "$scen_name" \
            --seed 42
        
        # 获取上一个命令的退出状态
        if [ $? -eq 0 ]; then
            echo "场景 $scen_name 运行完成。"
        else
            echo "场景 $scen_name 运行出错！继续下一个场景..."
            # 如果希望出错就完全停止，可以在这里加上 exit 1
        fi
        
        echo "" # 打印空行分隔
    fi
done

echo "所有场景运行结束。"