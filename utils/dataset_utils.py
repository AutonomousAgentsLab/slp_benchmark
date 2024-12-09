from datasets import Dataset, DatasetDict
from utils.constants import AudioConfig
from utils.audio_utils import extract_and_resample_audio, ultravox_audio_input_template,resample
import numpy as np

import logging
import librosa

# Create a logger for this module
logger = logging.getLogger(__name__)

def _group_data_by_speaker(dataset:Dataset):
    """
        Group data by speaker
    
        Args:
            dataset: A dataset containing audio samples
    
        Returns:
            grouped_data: A dictionary containing audio samples grouped by speaker, each audio sample is a instance of huggingface Audio object
    """
    
    speaker2data = {}
    speaker2age = {}
    
    
    def transform_dataset(sample):
        # audio_array = extract_and_resample_audio(sample)
        speaker = sample["speaker"]
        if speaker not in speaker2data:
            speaker2data[speaker] = {"audio": [], "prompt": []}
            speaker2age[speaker] = sample["age"]
        
        speaker2data[speaker]["audio"].append(sample["audio"])
        speaker2data[speaker]["prompt"].append(sample["prompt"])
        
        return sample
        
    dataset = dataset.map(transform_dataset)
    # for audio, speaker in zip(dataset["audio"], dataset["speaker"],dataset["prompt"]):
        
    #     if speaker not in grouped_data:
    #         grouped_data[speaker] = {"audio": []}
    #     grouped_data[speaker]["audio"].append(audio)
    
    # convert each values to dataset type
    for speaker in speaker2data.keys():
        speaker2data[speaker] = Dataset.from_dict(speaker2data[speaker])
    
    speaker2data = DatasetDict(speaker2data)
    # speaker2age = Dataset.from_dict(speaker2age)
    
    return speaker2data,speaker2age


def _concat_audio_by_time_limit(grouped_dataset: dict):
    """
        Concatenate audio samples from the same speaker up to a certain length limit.

        Args:
            a DatasetDict with speaker as key and its corresponding value is a Dataset with Audio objects and prompt text

        Returns:
            Same structure as input but with audio samples concatenated up to a certain length limit

    """
    
    raise NotImplementedError("concat_audio_by_speaker function is not implemented yet")
    
    # speaker2audiolist = {}
    
    # for speaker, audio_list in grouped_dataset.items():
    #     speaker2audiolist[speaker] = []
    #     current_audio = []
    #     current_length = 0
    #     for audio in audio_list:
    #         # print(audio)
    #         audio_array = extract_and_resample_audio(audio)
    #         length = len(audio_array)
    #         if length > AudioConfig.SEQUENCE_LENGTH_LIMIT:
    #             logger.warning(f'long audio clip detected for speaker {speaker} with file name {audio["path"]}. Skipping...')

    #             # logger.warning(f"long audio clip detected for speaker {speaker} with file name {audio["path"]}. Skipping...")
    #             continue
    #         if current_length + length > AudioConfig.SEQUENCE_LENGTH_LIMIT:
    #             audio_input_sample = (np.concatenate(current_audio), AudioConfig.SAMPLING_RATE) # ultarvox input format
    #             speaker2audiolist[speaker].append(audio_input_sample)
                
    #             current_audio = []
    #             current_length = 0
    #         current_audio.append(audio_array)
    #         current_length += length
    #     if current_audio: # Add any remaining audio
            
    #         audio_input_sample = (np.concatenate(current_audio), AudioConfig.SAMPLING_RATE)
    #         speaker2audiolist[speaker].append(audio_input_sample)
            
    
    
    # return speaker2audiolist
                
    
    

# def concat_audio_by_speaker(dataset:Dataset)->Dataset:
#     """
#         Concatenate audio samples from the same speaker up to a certain length limit.
    
#         Args:
#             dataset: A dataset containing audio samples
    
#         Returns:
#             speaker2audiolist{features: ['audio', 'speaker']}: A dataset containing concatenated
            
#     """
    
#     # 1. group data by speaker
    
#     speaker2data,speaker2age = _group_data_by_speaker(dataset)
#     # def extract_and_resample_audio_map(sample):
#     #     print(sample)
#     #     sampling_rate = sample["audio"]["sampling_rate"]
        
#     #     print("sampling_rate:",sampling_rate)
#     #     sample["audio"]["array"]= librosa.resample(sample["audio"]["array"], orig_sr=sampling_rate, target_sr=AudioConfig.SAMPLING_RATE)    
#     #     sample["audio"]["sampling_rate"] = AudioConfig.SAMPLE_RATE
        
#     #     return sample
#     # speaker2data.map(extract_and_resample_audio_map)
    
#     # speaker2audiolist = _concat_audio_by_time_limit(grouped_data)
    
#     return speaker2data

def _prep_input(speaker2data):
    
    speaker2input = {}
    
    for speaker,data in speaker2data.items():
        speaker2input[speaker] = []
        
        for audio in data["audio"]:
            audio_array = extract_and_resample_audio(audio)
            audio_input_sample =  ultravox_audio_input_template(audio_array, AudioConfig.SAMPLING_RATE)
            speaker2input[speaker].append(audio_input_sample)
            
    
    return speaker2input

def prep_dataset(dataset):
    
    # @TODO: implement this function
    # raise NotImplementedError("prep_dataset function is not implemented yet")
    
    # input_list = []
    # return input_list
    is_concat_audio = False # @TODO: implement this
    is_same_sr = False # @TODO: implement this
    speaker2data,speaker2age = _group_data_by_speaker(dataset)

    # preprocess audio: resample, concatenate
    if not is_same_sr:
        logger.info("Resampling audio...")
        speaker2data = speaker2data.map(resample, input_columns="audio", num_proc=4) # can be parallelized
        
    if is_concat_audio:
        for speaker in speaker2input.keys():
            speaker2data[speaker] = _concat_audio_by_time_limit(speaker2data[speaker])
    
    speaker2input = _prep_input(speaker2data)

    
    return speaker2input, speaker2age

if __name__ == "__main__":
    print("SEQUENCE_LENGTH_LIMIT:",AudioConfig.SEQUENCE_LENGTH_LIMIT)
    pass