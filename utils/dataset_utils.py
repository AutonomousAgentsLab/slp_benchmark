from datasets import Dataset, DatasetDict, Audio
from utils.constants import AudioConfig
from utils.audio_utils import ultravox_audio_input_template, concat_audio_by_time_limit
import numpy as np

import logging
import librosa

# Create a logger for this module
logger = logging.getLogger(__name__)



def _group_data_by_speaker(dataset:Dataset)->(DatasetDict, dict):
    """
        Group data by speaker
    
        Args:
            dataset: A dataset containing audio samples
    
        Returns:
            speaker2audio: A DatasetDict containing speaker id as key and each value is a dataset containing audio samples and corresponding prompts
            speaker2info: A dictionary containing speaker id as key and age as value (More info can be added later)
            
            Example:
                speaker2audio: DatasetDict({
                    36M: Dataset({
                        features: ['audio', 'trans'],
                        num_rows: 8
                    })
                })
    """
    
    speaker2audio = {}
    speaker2info = {}
    
    
    def transform_dataset(sample):
        # audio_array = extract_and_resample_audio(sample)
        speaker = sample["speaker"]
        if speaker not in speaker2audio:
            speaker2audio[speaker] = {"audio": [], "trans": []}
            speaker2info[speaker] = {
                "age": sample["age"]
                # More info can be added later
            }
        
        speaker2audio[speaker]["audio"].append(sample["audio"])
        speaker2audio[speaker]["prompt"].append(sample["prompt"])
        
        return sample
        
    dataset = dataset.map(transform_dataset)

    for speaker in speaker2audio.keys():
        speaker2audio[speaker] = Dataset.from_dict(speaker2audio[speaker])
    
    speaker2audio = DatasetDict(speaker2audio)
    # speaker2info = Dataset.from_dict(speaker2info)
    
    return speaker2audio,speaker2info


def _prep_input(speaker2audio):
    """
        Construct audio input for model which is a tuple (audio_array, sampling_rate)
        
        Args:
            speaker2audio: A dictionary containing speaker id as key and each value is a dataset containing audio samples and corresponding prompts
            
        Returns:
            speaker2input: A dictionary containing speaker id as key and each value is a list of audio samples in the format of ultravox input
        
        NOTE: Prompt is dumped for now
    """
    
    speaker2input = {}
    
    for speaker,data in speaker2audio.items():
        speaker2input[speaker] = []
        
        for audio in data["audio"]:
            audio_array = audio["array"]
            audio_input_sample =  ultravox_audio_input_template(audio_array, AudioConfig.SAMPLING_RATE)
            speaker2input[speaker].append(audio_input_sample)
            
    
    return speaker2input

def prep_dataset(dataset):
    """
        Prepare dataset for model input
    
        Args:
            dataset: A dataset containing audio samples
    
        Returns:
            speaker2input: A dictionary containing speaker id as key and each value is a list of audio samples in the format of ultravox input
            speaker2info: A dictionary containing speaker id as key and age as value (More info can be added later)
    """
    
    is_concat_audio = True # @TODO: implement this
    is_same_sr = False # @TODO: implement this (looks like ultavox can deal with different sampling rates)
    
    speaker2audio,speaker2info = _group_data_by_speaker(dataset)

    # print("speaker2audio:",speaker2audio)
    
    # preprocess audio: resample, concatenate
    if not is_same_sr:
        logger.info("Resampling audio...")
        speaker2audio.cast_column("audio", Audio(sampling_rate=AudioConfig.SAMPLING_RATE))
        
    # filter out long audio samples
    speaker2audio = speaker2audio.filter(lambda x: len(x["audio"]["array"]) <= AudioConfig.SEQUENCE_LENGTH_LIMIT)
        
    if is_concat_audio:
        for speaker in speaker2audio.keys():
            old_len = len(speaker2audio[speaker])
            speaker2audio[speaker] = concat_audio_by_time_limit(speaker2audio[speaker])
            new_len = len(speaker2audio[speaker])
            
            logger.info(f"{old_len} audio are concatenated into {new_len} audio samples for speaker {speaker}")
            
    
    # speaker2input = _prep_input(speaker2audio)

    
    return speaker2audio, speaker2info

if __name__ == "__main__":
    print("SEQUENCE_LENGTH_LIMIT:",AudioConfig.SEQUENCE_LENGTH_LIMIT)
    pass