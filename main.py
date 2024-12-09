from vllm import LLM, SamplingParams
from huggingface_hub import snapshot_download
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, GenerationConfig
import numpy as np
# import numpy as np
import librosa
from datasets import load_dataset
from datasets import disable_caching
disable_caching()


from utils import model_utils, input_utils, audio_utils, logger, dataset_utils

logger = logger.setup_logger(log_file="logs/project.log")

def main():

    # 1. init prompt
    num_audio = 1 # number of audio clips to input at a time
    
    llm,sampling_params = model_utils.init_ultravox(num_audio)
    
    
    # 2. prepare input
    # for each input: 
    #  - audio is a list of tuples (audio_array, sampling_rate)
    #  - prompt is the text prompt for the model
    
    prompt = "You are a highly experienced Speech-Language Pathologist (SLP). Your task is to analyze the audio as an SLP would and provide a clear diagnosis based on your professional expertise. Focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with one of the following definitive outcomes: 'Healthy' (indicating typical speech-language development) or 'Unhealthy' (indicating potential concerns). Please provide a brief explanation for your conclusion."
    audio = [(np.zeros(15*16000,dtype=np.float32), 16000)]
    
    
    # 3. apply template to input
    # convert audio and prompt to ultravox input format which is like:
    #  NOTE: this is one single input. the length of the audio list is num_audio.
    # { 
    #     "prompt": "prompt text",
    #     "mm_data": {
    #         "audio": [(audio_array1, sampling_rate1), (audio_array2, sampling_rate2), ...]
    #     }
    
    model_input = input_utils.ultravox_input_template(audio, prompt)
    
    
    # 4. generate output
    # @TODO: create a output utils to handle the output
    outputs = llm.generate(model_input, sampling_params)
    
    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
        logger.info("generated_text:{generated_text}")
    


if __name__ == "__main__":
    logger.info("Starting the program")
    main()

    