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

from utils import model_utils, audio_utils, log_config, dataset_utils
from utils import ultravox
import time

import argparse
# logger = logger.setup_logger(log_file="logs/project.log")

def arg_parser():
    
    parser = argparse.ArgumentParser(description="Run the SpeechEval")
    parser.add_argument("--dataset_name", type=str, default="MagicLuke/UltraSuite-Cleft-Audio", help="Name of the dataset to be used")
    parser.add_argument("--split", type=str, default="train", help="Split of the dataset to be used")
    parser.add_argument("--prompt_version", type=str, default="v2.4", help="Version of the output")
    parser.add_argument("--log_file", type=str, default="logs/test.log", help="Log file")
    args = parser.parse_args()
    
    return args
    
    

def main():
    args = arg_parser()
    logger = log_config.setup_logger(log_file=args.log_file)
    logger.info("Starting the program")
    start_time = time.time()
    # # 1. init prompt
    num_audio = 1 # number of audio clips to input at a time

    llm,sampling_params = ultravox.model_init(num_audio)
    
    # 2. prepare input
    # for each input: 
    #  - audio is a list of tuples (audio_array, sampling_rate)
    #  - prompt is the text prompt for the model
    
    # dataset = load_dataset("MagicLuke/UltraSuite-Cleft-Audio",split="train")
    # dataset = load_dataset("MagicLuke/UltraSuite-UPX-Audio",split="train")
    # dataset = load_dataset("MagicLuke/UltraSuite-UXTD-Audio",split="train")
    # dataset = load_dataset("MagicLuke/UltraSuite-UX2020-Audio",split="train")
    # dataset = load_dataset("MagicLuke/UltraSuite-UXSSD-Audio",split="train")
    
    dataset = load_dataset(args.dataset_name,"default",split=args.split)
    # dataset = dataset.select(range(4))
    # print(dataset)
    tic = time.time()
    speaker2audio, speaker2info = dataset_utils.prep_dataset(dataset)
    
    speaker2inputs = ultravox.transform_audio(speaker2audio)
    toc = time.time()
    logger.info(f"Time taken to prepare dataset: {toc-tic}")
    
    # output_dict = {}
    for speaker in speaker2inputs.keys():
        speaker2inputs[speaker]["generated_text"] = []
        speaker2inputs[speaker]["prompt"] = []

        
        # More attributes can be added later
        age = speaker2info[speaker]["age"]
        
        for audios, trans in zip(speaker2inputs[speaker]["audio"], speaker2inputs[speaker]["trans"]):
            # prompt = f"You are a highly experienced Speech-Language Pathologist (SLP). This kid is {age} years old. The prompt text with utterance recording date/time is {trans}. Provide a clear diagnosis based on your professional expertise. Focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with the most likely result: 'Healthy' (indicating typical speech-language development) or 'Unhealthy' (indicating potential concerns). And provide a brief explanation for your conclusion."
            # prompt = f"You are a highly experienced Speech-Language Pathologist (SLP). This kid is {age} years old. The prompt text with utterance recording date/time is {trans}. Based on your professional expertise, focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with only 'Healthy' or 'Unhealthy' (indicating potential concerns). Do not provide any explanation for your conclusion." # v2.1
            
            # prompt = f"""You are a highly experienced Speech-Language Pathologist (SLP). An audio recording will be provided, typically consisting of a speech prompt from a pathologist followed by a child's repetition. Based on your professional expertise:
            # 1. Assess the child's speech in the recording for signs of typical development or potential speech-language disorder.
            # 2. Conclude your analysis with one of the following labels only: 'Healthy' (typical development) or 'Unhealthy' (potential concerns).
            # 3. Provide your response without any additional explanation, commentary, or unnecessary text.
            # Note:
            # The child's age is {age}. 
            # The prompt text and the utterance recording date/time are as follows: {trans}.""" # v2.2
            
            # prompt = f"""You are a highly experienced Speech-Language Pathologist (SLP). An audio recording will be provided, typically consisting of a speech prompt from a pathologist followed by a child's repetition. Based on your professional expertise:
            # 1. Assess the child's speech in the recording for signs of typical development or potential speech-language disorder.
            # 2. Conclude your analysis with one of the following labels only: 'Healthy' (typical development) or 'Unhealthy' (potential concerns).
            # 3. Provide your response without any additional explanation, commentary, or unnecessary text. Only 'Healthy' or 'Unhealthy'.
            # Note:
            # The child's age is {age}. 
            # The prompt text and the utterance recording date/time are as follows: {trans}.""" # v2.3
            # prompt = f"""You are a highly experienced Speech-Language Pathologist (SLP). An audio recording will be provided, typically consisting of a speech prompt from a pathologist followed by a child's repetition. Based on your professional expertise:
            # 1. Assess the child's speech in the recording for signs of typical development or potential speech-language disorder.
            # 2. Conclude your analysis with one of the following labels only: 'Healthy' (typical development) or 'Unhealthy' (potential concerns).
            # 3. Provide your response without any additional explanation, commentary, or unnecessary text.
            # Note:
            # The child's age is {age}. 
            # """ # v1.2
            # prompt = "what is in the audio?"
            
            prompt = f"""
            You are a highly experienced Speech-Language Pathologist (SLP). An audio recording will be provided, typically consisting of a speech prompt from a pathologist followed by a child's repetition. Based on your professional expertise:
            1. Assess the child's speech in the recording for signs of typical development or potential speech-language disorder.
            2. Conclude your analysis with one of the following labels only: 'Typical' (speech within normal limits) or 'Atypical' (potential concern).
            3. Provide your response without any additional explanation, commentary, or unnecessary text. Only 'Typical' or 'Atypical'.

            Note:
            The child's age is {age}.
            The prompt text and the utterance recording date/time are as follows: {trans}.
            """ # v2.4
            model_input = ultravox.apply_input_template(audios,prompt)
            # print(model_input)
            outputs = llm.generate(model_input, sampling_params)
            
            
            generated_text = "".join([o.outputs[0].text for o in outputs])
            # print(generated_text)
            speaker2inputs[speaker]["prompt"].append(prompt)
            speaker2inputs[speaker]["generated_text"].append(generated_text)
           
        
    output_dict = ultravox.inverse_transform_audio(speaker2inputs)
    output_dict.push_to_hub(args.dataset_name,config_name=args.prompt_version)
    # print(output_dict)
    end_time = time.time()
    logger.info(f"Time taken for model inference: {end_time-start_time}s")


if __name__ == "__main__":
    main()

    