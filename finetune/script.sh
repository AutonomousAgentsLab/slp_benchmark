export CUDA_VISIBLE_DEVICES=0,1,2,3
python main.py \
    --model_name Qwen/Qwen2.5-Omni-3B \
    --niteration 5 \
    --nsample 1000