export PYTHONPATH=$PYTHONPATH:$(pwd)

export CUDA_VISIBLE_DEVICES=7

/home/hujiacong/wjx/miniconda3/bin/python test.py \
    --model_path /storage/hujiacong/zxd/datasets/lora/ChannelEstimation/deepmimo/gen/city_1_losangeles_3p5_s.pth \
    --data_path /storage/hujiacong/zxd/datasets/deepmimo/ChannelEstimation/datasets/train/city_0_newyork_3p5 \
    --batch_size 64 \
    --snr 0