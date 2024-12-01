import transformers
from transformers import AutoModel
import librosa
from datasets import load_dataset
import numpy as np

from datasets import load_dataset
from vllm import LLM, SamplingParams
# from huggingface_hub import snapshot_download
import torch
# from datasets import load_dataset
from transformers import AutoTokenizer, GenerationConfig

def main():
    # load dataset
    dataset = load_dataset("MagicLuke/UltraSuite-Cleft-Audio")
    
    dataset = dataset["train"].select(range(10)) # only select part of the dataset
    
    def dataset_prep(sample):
        # extract the audio array by sr=16000
        input_values = sample["audio"]["array"]
        
        # change sample rate from 22050 to 16000
        input_values = librosa.resample(input_values, orig_sr=22050, target_sr=16000)
        
        sample["input_values"] = input_values
        
        return sample

    dataset = dataset.map(dataset_prep, remove_columns=["audio"])

    ############################
    
    model_name= "fixie-ai/ultravox-v0_4_1-llama-3_1-8b"
    model = AutoModel.from_pretrained(model_name,trust_remote_code=True)
    
    
    ############################
    
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model.config.text_model_id or model.config.text_config._name_or_path,
        trust_remote_code=True
    )
    audio_processor = transformers.AutoProcessor.from_pretrained(
        model.config.audio_model_id or model.config.audio_config._name_or_path,
        trust_remote_code=True
    )
    
    from src.ultravox_processing import UltravoxProcessor
    # Note: the UltravoxProcessor is a custom processor that combines the audio and text processors
    #   which depend on two file in src folder
    
    processor = UltravoxProcessor(
        audio_processor=audio_processor,
        tokenizer=tokenizer,
        stack_factor=model.config.stack_factor,
    )

    ############################
    # Apply the processor to text
    
    prompt = "You are a highly experienced Speech-Language Pathologist (SLP). I will provide you with a recording of a child’s speech. Your task is to analyze the recording as an SLP would and provide a clear diagnosis based on your professional expertise. Focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with one of the following definitive outcomes: 'Healthy' (indicating typical speech-language development) or 'Unhealthy' (indicating potential concerns). Please provide a brief explanation for your conclusion."
    turns = [
    {
        "role": "system",
        "content": prompt
    },
    ]
    text = processor.tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)

    ############################
    # Apply the processor to audio
    # TODO: concatenate more audio
    audio = np.array(dataset[0]["input_values"])
    
    input = processor(
        text=text,
        audio=audio,
        sampling_rate=16000,
    )
    
    if "audio_values" in input:
        input["audio_values"] = input["audio_values"].to(model.dtype)
    
    ############################
    # load vllm model
    
    model_name = "fixie-ai/ultravox-v0_4_1-llama-3_1-8b"
    # Load model
    llm = LLM(
        model=model_name,
        gpu_memory_utilization=0.7,
        tensor_parallel_size=torch.cuda.device_count(),
        dtype=torch.float16,
    )
    try:
        generation_config = GenerationConfig.from_pretrained(model_name)
        sampling_params = SamplingParams(
            temperature=generation_config.temperature,
            top_p=generation_config.top_p,
            max_tokens=256,
            stop_token_ids=generation_config.eos_token_id,
        )
    except:
        # Use default sampling params
        sampling_params = SamplingParams(
            max_tokens=256,
        )


    
    ############################
    
   
    
    llm_output = llm.generate(input, sampling_params)
    # print(llm_output[0][input_len:])
    print(llm_output)
    return 0

if __name__ == "__main__":
    main()