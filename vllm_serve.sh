model_name=fixie-ai/ultravox-v0_4

NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)


vllm serve $model_name \
    --tensor-parallel-size $NUM_GPUS \
    --trust-remote-code
