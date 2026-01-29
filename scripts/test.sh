export PYTHONPATH=$PYTHONPATH:$(pwd)

export CUDA_VISIBLE_DEVICES=5

python test.py \
    --model_path exps/exp1_0db/best_transformer.pth \
    --data_path /storage/hujiacong/zxd/datasets/deepmimo/ChannelEstimation/datasets/city_81_seoul_3p5 \
    --batch_size 512 