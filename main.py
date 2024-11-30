from vllm import LLM, SamplingParams
from huggingface_hub import snapshot_download
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, GenerationConfig


if __name__ == "__main__":

    DEFAULT_CHAT_TEMPLATE = """{{- bos_token }}
    {#- System message #}
    {%- if messages[0]['role'] == 'system' %}
    {%- set system_message = messages[0]['content']|trim %}
    {%- set messages = messages[1:] %}
    {%- else %}
    {%- set system_message = \"\" %}
    {%- endif %}
    {{- \"SYSTEM:\\n\" }}
    {{- system_message }}
    {{- \"END_SYSTEM\n\" }}

    {%- for message in messages %}
    {%- if message['role'] in ['user', 'assistant'] %}
    {{- message['role'].upper() + ':\\n' + message['content'] | trim + '\\nEND_' + message['role'].upper() + '\\n' }}
    {%- endif %}
    {%- endfor %}
    {%- if add_generation_prompt %}
    {{- 'ASISSTANT:\\n' }}
    {%- endif %}"""

    model_name = "gpt-omni/mini-omni"
    dataset_name = "MagicLuke/UltraSuite"
    data_folder = snapshot_download(repo_id=dataset_name, repo_type="dataset")
    # dataset = load_dataset("MagicLuke/UltraSuite","cleft", trust_remote_code=True)

    # Load model
    llm = LLM(
        model=model_name,
        gpu_memory_utilization=0.7,
        tensor_parallel_size=torch.cuda.device_count(),
        dtype=torch.float16,
    )

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.chat_template is None:
        # In case the model does not have a chat template, create a default one
        tokenizer.chat_template = DEFAULT_CHAT_TEMPLATE
