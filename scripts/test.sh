export PYTHONPATH=$PYTHONPATH:$(pwd)

export CUDA_VISIBLE_DEVICES=7

python test.py \
    --model_path exps/base/0dB/seed42/base/best.pth \
    --data_path /storage/hujiacong/zxd/datasets/deepmimo/ChannelEstimation/datasets/city_0_newyork_3p5 \
    --batch_size 64 \
    --snr 0