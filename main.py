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




# def prep_dataset(dataset):
#     """
#         Prepare the dataset for ultravox model
#     """
    
#     def prep_dataset(sample):
#         """
#             A map function to 
#                 1. extract the audio array from audio object
#                 2. resample the audio array from 22050 to 16000
#                 3. add the sequence length of the audio array to the sample for ease of filtering and concatenation later
                
#             Args:
#                 sample: A sample from the dataset
                
#             Returns:
#                 sample: The sample with the audio array resampled to 16000 and the sequence length of the audio array added
                
#         """
#         array = np.array(sample["audio"]["array"])
#         # print(len(array))
#         sample["audio_input"] = librosa.resample(array, orig_sr=22050, target_sr=16000)
        
#         sample["sequence_length"] = len(sample["audio_input"])
#         # print(sample["sequence_length"])
#         return sample

#     dataset = dataset.map(prep_dataset, remove_columns=["audio"])
    
#     SEQUENCE_LENGTH_LIMIT = 16000 * 30  # Example: 10 seconds for a 16kHz sample rate

#     dataset = dataset.filter(lambda x: x["sequence_length"] <= SEQUENCE_LENGTH_LIMIT)
    
#     def concatenate_audio(examples):
#         """
#             A map function to concatenate audio samples from the same speaker up to a certain length limit.
        
#             Args:
#                 examples: A batch of examples from the dataset (in this case the whole dataset)
            
#             Returns:
#                 concatenated_data: A dictionary containing the concatenated audio samples and their sequence
#         """
#         grouped_data = {}
#         # Group data by speaker
#         for audio, speaker, seq_len in zip(examples["audio_input"], examples["speaker"], examples["sequence_length"]):
#             if speaker not in grouped_data:
#                 grouped_data[speaker] = {"audio": [], "sequence_length": []}
#             grouped_data[speaker]["audio"].append(audio)
#             grouped_data[speaker]["sequence_length"].append(seq_len)

#         concatenated_data = {"audio": [], "sequence_length": [], "speaker": []}
#         # Concatenate audio for each speaker
#         for speaker, data in grouped_data.items():
#             current_audio = []
#             current_length = 0
#             for audio, length in zip(data["audio"], data["sequence_length"]):
#                 if length > SEQUENCE_LENGTH_LIMIT: # Skip long audio
#                     print(length)
#                     continue
#                 if current_length + length > SEQUENCE_LENGTH_LIMIT:
#                     # Save the current concatenated audio
#                     # print("current_length:",current_length)
#                     # print("length:",length)
#                     concatenated_data["audio"].append(
#                         np.concatenate(current_audio) if len(current_audio) > 1 else (current_audio[0] if current_audio else np.array([]))
#                         # np.concatenate(current_audio) if len(current_audio) > 1 else ()
#                     )
#                     concatenated_data["sequence_length"].append(current_length)
#                     concatenated_data["speaker"].append(speaker)
#                     current_audio = []
#                     current_length = 0
#                 current_audio.append(audio)
#                 current_length += length
#             if current_audio:  # Add any remaining audio
#                 concatenated_data["audio"].append(
#                     np.concatenate(current_audio) if len(current_audio) > 1 else current_audio[0]
#                 )
#                 concatenated_data["sequence_length"].append(current_length)
#                 concatenated_data["speaker"].append(speaker)

#         return concatenated_data

#     new_dataset = dataset.map(
#         concatenate_audio,
#         batched=True,
#         batch_size=len(dataset),  # Process the entire dataset at once
#         remove_columns=["prompt", "age", "audio_input"],  # Remove unnecessary columns
#     )

    
#     return new_dataset


# def sample_audio(dataset, audio_count: int):
#     """
#         Sample first n audio from the dataset
        
#         Args:
#             dataset: the dataset
#             audio_count: the number of audio samples to extract
            
#         Returns:
#             audio: audio list in the format of ultravox input
#     """
#     samples = dataset.select(range(audio_count))
    
#     audio = []
    
#     def extract_audio(sample):
#         audio.append((np.array(sample["audio"],dtype=np.float32), 16000))
        
#     samples.map(extract_audio)
    
#     return audio


from utils import model_utils, input_utils, audio_utils, logger, dataset_utils

logger = logger.setup_logger(log_file="logs/project.log")

def main():

    dataset = load_dataset("MagicLuke/UltraSuite-Cleft-Audio",split="train")
    dataset = dataset.select(range(16))

    # dataset = dataset_utils.concat_audio_by_speaker(dataset)
    dataset = dataset_utils.prep_dataset(dataset)
    
    print(dataset)
    # num_audio = 1 # number of audio clips to input at a time
    
    # llm,sampling_params = model_utils.init_ultravox(num_audio)
    
    
    # # I don't know how to construct input for model
    # # challenge1: need to group by speaker
    # # Solution: use datadict to store audio list for each speaker
    # # challenge2: need to construct a list every N audio clips
    
    
    # # # audio = sample_audio(dataset, num_audio)
    # # audio = []
    
    # # for i in range(num_audio):
    # #     sample = dataset[i]
    # #     audio_sample = audio_utils.construct_audio(sample)
    # #     audio.append(audio_sample)
    
    
    # # prompt = "You are a highly experienced Speech-Language Pathologist (SLP). I will provide you with a recording of a child’s speech. Your task is to analyze the recording as an SLP would and provide a clear diagnosis based on your professional expertise. Focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with one of the following definitive outcomes: 'Healthy' (indicating typical speech-language development) or 'Unhealthy' (indicating potential concerns). Please provide a brief explanation for your conclusion."
    # prompt = "You are a highly experienced Speech-Language Pathologist (SLP). Your task is to analyze the audio as an SLP would and provide a clear diagnosis based on your professional expertise. Focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with one of the following definitive outcomes: 'Healthy' (indicating typical speech-language development) or 'Unhealthy' (indicating potential concerns). Please provide a brief explanation for your conclusion."
    # # prompt = "what the audio is about:"

    # model_input = input_utils.ultravox_input_template(audio, prompt)
    
    # # prompt = "what is the audio about?"
    # # llm, prompt, stop_token_ids = init_ultravox(prompt, num_audio)
    
    
    # outputs = llm.generate(model_input, sampling_params)
    
    # for o in outputs:
    #     generated_text = o.outputs[0].text
    #     print(generated_text)
    #     logger.info("generated_text:{generated_text}")
    
    



if __name__ == "__main__":
    logger.info("Starting the program")
    main()

    