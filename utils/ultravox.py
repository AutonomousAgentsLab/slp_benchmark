'''
    This file collect utils for ultravox model
    
'''
import logging

# Create a logger for this module
logger = logging.getLogger(__name__)

from transformers import AutoTokenizer
import torch
from vllm import LLM, SamplingParams

from utils.constants import UltraVoxConfig, AudioConfig
from vllm.sampling_params import GuidedDecodingParams

from transformers import AutoTokenizer
import numpy as np

from datasets import Dataset, DatasetDict, Audio


MODEL_NAME = UltraVoxConfig.MODEL_NAME
AUDIO_COUNT = UltraVoxConfig.AUDIO_COUNT

def model_init(audio_count:int = AUDIO_COUNT):
    """
        Initialize ultravox model
        
        Args:
            audio_count: number of audio clips
            
        Returns:
            llm: ultravox model
            sampling_params: sampling parameters
    """
    

    llm = LLM(model=MODEL_NAME, 
              limit_mm_per_prompt={"audio": audio_count},
              enforce_eager=True,
              enable_chunked_prefill=False,
              tensor_parallel_size=torch.cuda.device_count(),
              trust_remote_code=True
              )
    
    
    guided_decoding_params = GuidedDecodingParams(choice=["0:Typical", "1:Atypical"])

    sampling_params = SamplingParams(temperature=UltraVoxConfig.TEMPERATURE,
                                max_tokens=UltraVoxConfig.MAX_TOKENS,
                                stop_token_ids=UltraVoxConfig.STOP_TOKEN,
                                guided_decoding=guided_decoding_params
                            )
        
        
    return llm, sampling_params




def apply_prompt_template(question: str, audio_count: int = AUDIO_COUNT):
    """
        Get ultravox prompt
        
        Args:
            audio_count: number of audio clips
            question: the question to be asked
            
        Returns:
            prompt: ultravox prompt
    """
    model_name = MODEL_NAME
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    messages = [{
        'role':
        'user',
        'content':
        "<|audio|>\n" * audio_count + question
    }]
    prompt = tokenizer.apply_chat_template(messages,
                                           tokenize=False,
                                           add_generation_prompt=True)
    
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
    if audio_count != AUDIO_COUNT:
        logger.warning(f"Default is set to process {AUDIO_COUNT} audio clips at a time, got {audio_count} audio clips")
    
    prompt = apply_prompt_template(question,audio_count=audio_count)
    
    mm_data = {
        "audio": audio
    }
    
    ultravox_input = {
        "prompt": prompt,
        "multi_modal_data": mm_data
    }
    
    return ultravox_input

def get_audio_input_sample(audio):
    return audio["array"], audio["sampling_rate"]

def transform_audio(speaker2audio):

    '''
        Convert audio data into input format for ultravox model
        
        Args:
            speaker2audio: dictionary with speaker as key and audio data as value
            
        Returns:
            speaker2audio_inputs: dictionary with speaker as key and audio input data as value
    '''

    speaker2audio_inputs = {}
    for speaker,data in speaker2audio.items():
        # first convert each audio into input format 
        audio_list = []
        trans_list = []
        for audio, trans in zip(data["audio"],data["trans"]):
            audio_sample = get_audio_input_sample(audio)
            
            audio_list.append(audio_sample)
            trans_list.append(trans)
        
        # construct input list based on num_audio
        
        # speaker2audio_inputs[speaker] = [audio_list[i:i+AUDIO_COUNT] for i in range(0, len(audio_list), AUDIO_COUNT)]
        audio_input_list = [audio_list[i:i+AUDIO_COUNT] for i in range(0, len(audio_list), AUDIO_COUNT)]
        audio_trans_list = ["".join(trans_list[i:i+AUDIO_COUNT]) for i in range(0, len(trans_list), AUDIO_COUNT)]
        
        # print(audio_input_list)
        # print(audio_trans_list)
        speaker2audio_inputs[speaker] = {
            "audio":audio_input_list,
            "trans":audio_trans_list
        }    
    
    
    return speaker2audio_inputs


def inverse_transform_audio(speaker2audio_inputs):
    
    output_dict = {}
    for speaker in speaker2audio_inputs.keys():
        speaker2audio = speaker2audio_inputs[speaker]
        
        output_dict[speaker] = {
            "audio": [],
            "prompt": speaker2audio_inputs[speaker]["prompt"],
            "generated_text": speaker2audio_inputs[speaker]["generated_text"]
        }
        
        for audio_list in speaker2audio["audio"]:
            audio_array = np.concatenate([a[0] for a in audio_list])
            output_dict[speaker]["audio"].append({
                "array": audio_array,
                "sampling_rate": AudioConfig.SAMPLING_RATE
            })
            
        
        output_dict[speaker] = Dataset.from_dict(output_dict[speaker])
        output_dict[speaker] = output_dict[speaker].cast_column("audio", Audio(sampling_rate=AudioConfig.SAMPLING_RATE))
        
    output_dict = DatasetDict(output_dict)
    
    return output_dict

