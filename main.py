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

from utils import constants
from datasets import Dataset, DatasetDict, Audio

from utils import model_utils, input_utils, audio_utils, logger, dataset_utils
from utils import ultravox
import time
logger = logger.setup_logger(log_file="logs/project.log")

def main():
    start_time = time.time()
    # # 1. init prompt
    num_audio = 1 # number of audio clips to input at a time

    llm,sampling_params = model_utils.init_ultravox(num_audio)
    
    # 2. prepare input
    # for each input: 
    #  - audio is a list of tuples (audio_array, sampling_rate)
    #  - prompt is the text prompt for the model
    
    dataset = load_dataset("MagicLuke/UltraSuite-Cleft-Audio",split="train")
    # dataset = dataset.select(range(4))
    tic = time.time()
    speaker2audio, speaker2info = dataset_utils.prep_dataset(dataset)
    
    speaker2inputs = ultravox.transform_audio(speaker2audio)
    toc = time.time()
    logger.info(f"Time taken to prepare dataset: {toc-tic}")
    
    output_dict = {}
    for speaker in speaker2inputs.keys():
        
        if speaker not in output_dict:
            output_dict[speaker] = {
                "prompt": [],
                "audio": [],
                "generated_text": []
            }
        
        # More attributes can be added later
        age = speaker2info[speaker]["age"]
        
        for audios, trans in zip(speaker2inputs[speaker]["audio"], speaker2inputs[speaker]["trans"]):
            prompt = f"You are a highly experienced Speech-Language Pathologist (SLP). This kid is {age} years old. The prompt text with utterance recording date/time is {trans}. Provide a clear diagnosis based on your professional expertise. Focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with the most likely result: 'Healthy' (indicating typical speech-language development) or 'Unhealthy' (indicating potential concerns). And provide a brief explanation for your conclusion."
            model_input = ultravox.apply_input_template(audios,prompt)
            
            outputs = llm.generate(model_input, sampling_params)
            
            
            generated_text = "".join([o.outputs[0].text for o in outputs])
            print(generated_text)
            # break
            audio_array = np.concatenate([a[0] for a in audios]) # each item in audio is a tuple (audio_array, sampling_rate)
            output_dict[speaker]["prompt"].append(prompt)
            output_dict[speaker]["audio"].append({
                "array": audio_array,
                "sampling_rate": constants.AudioConfig.SAMPLING_RATE
            })
            output_dict[speaker]["generated_text"].append(generated_text)
            
        output_dict[speaker] = Dataset.from_dict(output_dict[speaker])
        output_dict[speaker] = output_dict[speaker].cast_column("audio", Audio(sampling_rate=constants.AudioConfig.SAMPLING_RATE))
            
            
            
        
        
    output_dict = DatasetDict(output_dict)
    output_dict.push_to_hub("MagicLuke/UltraSuite-Cleft-Audio",config_name="v2.0")
    
    end_time = time.time()
    logger.info(f"Time taken for model inference: {end_time-start_time}s")


if __name__ == "__main__":
    logger.info("Starting the program")
    main()

    