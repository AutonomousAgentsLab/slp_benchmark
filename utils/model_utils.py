import logging

# Create a logger for this module
logger = logging.getLogger(__name__)

from transformers import AutoTokenizer
import torch
from vllm import LLM, SamplingParams
from utils.constants import UltraVoxConfig

def init_ultravox(audio_count: int):
    """
        Initialize ultravox model
        
        Args:
            audio_count: number of audio clips
            
        Returns:
            llm: ultravox model
            sampling_params: sampling parameters
    """
    
    model_name = "fixie-ai/ultravox-v0_4"

    llm = LLM(model=model_name, 
              limit_mm_per_prompt={"audio": audio_count},
              tensor_parallel_size=torch.cuda.device_count()
              )
    
    
    sampling_params = SamplingParams(temperature=UltraVoxConfig.TEMPERATURE,
                                max_tokens=UltraVoxConfig.MAX_TOKENS,
                                stop_token_ids=UltraVoxConfig.STOP_TOKEN)
        
    return llm, sampling_params

# def (dataset, prompt)