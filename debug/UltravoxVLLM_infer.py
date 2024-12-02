import torch

from transformers import AutoTokenizer

from vllm import LLM, SamplingParams
from vllm.assets.audio import AudioAsset
from vllm.utils import FlexibleArgumentParser

from datasets import load_dataset
from datasets import disable_caching
disable_caching()
import numpy as np
import librosa


def init_ultravox(question: str, audio_count: int):
    model_name = "fixie-ai/ultravox-v0_4"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    messages = [{
        'role':
        'user',
        'content':
        "<|reserved_special_token_0|>\n" * audio_count + question
    }]
    prompt = tokenizer.apply_chat_template(messages,
                                           tokenize=False,
                                           add_generation_prompt=True)

    llm = LLM(model=model_name, 
              limit_mm_per_prompt={"audio": audio_count},
              tensor_parallel_size=torch.cuda.device_count()
              )
    stop_token_ids = None
    return llm, prompt, stop_token_ids


def get_audio(audio_count: int):
    
    # dataset_path = "/ws/ifp-54_2/hasegawa/haolong2/AI4EE/allm_slp/data/UltraSuite/UltraSuite.py"
    dataset = load_dataset("MagicLuke/UltraSuite-Cleft-Audio")
    dataset = dataset["train"].select(range(audio_count))
    # print(dataset)
    audio = []

    def extract_audio(sample):
        # extract the audio array by sr=16000
        
        input_values = np.array(sample["audio"]["array"])
        # print(input_values)
        # change sample rate from 22050 to 16000
        input_values = librosa.resample(input_values, orig_sr=22050, target_sr=16000)
        
        audio_sample = (np.array(input_values,dtype=np.float32), 16000)
        # print(audio)
        audio.append(audio_sample)
        return sample

    dataset = dataset.map(extract_audio)
    
    print(f"extracted {len(audio)} audio samples")
    
    return audio

def main():
    num_audio = 2
    audio = get_audio(num_audio)
    
    prompt = "what is the audio about?"
    llm, prompt, stop_token_ids = init_ultravox(prompt, num_audio)
    
    sampling_params = SamplingParams(temperature=0.2,
                                    max_tokens=256,
                                    stop_token_ids=stop_token_ids)
    
    mm_data={
        "audio": audio
    }
    
    input={
        "prompt": prompt,
        "multi_modal_data": mm_data
    }
    
    outputs = llm.generate(input, sampling_params)
    
    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
    
    
        
    

if __name__ == "__main__":
    main()