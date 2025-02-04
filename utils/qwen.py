import torch
from vllm import LLM, SamplingParams

model_name = "Qwen/Qwen2-Audio-7B-Instruct"
stop_token = None

def model_init(audio_count:int = 1):
    """
        Initialize ultravox model
        
        Args:
            audio_count: number of audio clips
            
        Returns:
            llm: ultravox model
            sampling_params: sampling parameters
    """
    

    llm = LLM(model=model_name,
              max_model_len=4096,
              max_num_seqs=5,
              limit_mm_per_prompt={"audio": audio_count})
    
    
    sampling_params = SamplingParams(temperature=0.5,
                                max_tokens=512,
                                stop_token_ids=stop_token)
        
    return llm, sampling_params


def apply_prompt_template(question: str, audio_count: int = 1):
    """
        Get ultravox prompt
        
        Args:
            audio_count: number of audio clips
            question: the question to be asked
            
        Returns:
            prompt: ultravox prompt
    """
    audio_in_prompt = "".join([
        f"Audio {idx+1}: "
        f"<|audio_bos|><|AUDIO|><|audio_eos|>\n" for idx in range(audio_count)
    ])
    
    prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\n"
              f"{audio_in_prompt}{question}<|im_end|>\n"
              "<|im_start|>assistant\n")
    
    return prompt


def apply_input_template(audio:list, question: str,)->dict:
    """
        Create ultravox input template
        
        Args:
            audio: audio list in the format of ultravox input
            question: the question to be asked
            
        Returns:
            ultravox_input: ultravox input
    """
    
    audio_count = len(audio)
    # if audio_count != AUDIO_COUNT:
    #     logger.warning(f"Default is set to process {AUDIO_COUNT} audio clips at a time, got {audio_count} audio clips")
    
    prompt = apply_prompt_template(question,audio_count=audio_count)
    
    mm_data = {
        "audio": audio
    }
    
    qwen_input = {
        "prompt": prompt,
        "multi_modal_data": mm_data
    }
    
    return qwen_input