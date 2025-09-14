
## Install vLLM that supports Qwen-2 Omni
To install the vLLM version that supports Qwen-2 Omni, follow these steps:
```bash
git clone -b qwen2_omni_public https://github.com/fyabc/vllm.git
cd vllm
git checkout de8f43fbe9428b14d31ac5ec45d065cd3e5c3ee0
pip install setuptools_scm torchdiffeq resampy x_transformers qwen-omni-utils accelerate
pip install -r requirements/cuda.txt
pip install --upgrade setuptools wheel
pip install .
```

## How to run experiment
Below is an example to finetune Qwen2.5-Omni-3B model with UltraSuite dataset.

```bash
export CUDA_VISIBLE_DEVICES=0
python main.py --niteration 5
```

## How to upload finetuned model to HuggingFace
```bash
python upload_model.py \
    --model_path [finetuned_model_path] \
    --hub_model_id [your_org/your_model_name]
```