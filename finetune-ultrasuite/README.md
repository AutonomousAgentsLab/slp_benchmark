# Finetune with UltraSuite dataset

## How to create UltraSuite dataset
Follow below instructions to create data to train models with LLaMa-Factory framework.

```bash
git clone https://huggingface.co/datasets/SAA-Lab/SLPHelmUltraSuite
git clone https://huggingface.co/datasets/SAA-Lab/SLPHelmUltraSuitePlus
python process_data.py UltraSuite
python process_data.py UltraSuitePlus
python create_dataset.py ultrasuite.json ultrasuiteplus.json 1000
```

## How to finetune
Below is an example to finetune Qwen2.5-Omni-7B model with UltraSuite dataset.

```bash
export CUDA_VISIBLE_DEVICES=1
export DISABLE_VERSION_CHECK=1

# Run the training
llamafactory-cli train configs/qwen2_5omni_7b_lora_sft.yaml

# Merge the LoRA weights with the base model
python scripts/qwen_omni_merge.py merge_lora \
    Qwen/Qwen2.5-Omni-7B \
    saves/qwen2_5omni-7b-ultrasuite_woa/lora/sft \
    --save_path output/qwen2_5omni-7b-ultrasuite_woa
```