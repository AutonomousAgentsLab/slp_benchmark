import logging
from utils.constants import AudioConfig
# Create a logger for this module
logger = logging.getLogger(__name__)
import numpy as np
import librosa

SAMPLING_RATE = AudioConfig.SAMPLING_RATE

def resample(audio, target_sr=SAMPLING_RATE):
    """
        Resample audio
        
        Args:
            audio: dataset Audio object, which contains keys "array" and "sampling_rate" at least
            
        Returns:
            audio: same dataset Audio object with resampled audio array
    """
    array = np.array(audio["array"])
    orig_sr = audio["sampling_rate"]
    
    resampled_arrary = librosa.resample(array, orig_sr=orig_sr, target_sr=target_sr)
    
    audio["array"] = resampled_arrary
    audio["sampling_rate"] = target_sr
    
    return audio

def extract_and_resample_audio(sample):
    audio_array = np.array(sample["array"])
    sampling_rate = sample["sampling_rate"]
    
    audio_array = librosa.resample(audio_array, orig_sr=sampling_rate, target_sr=SAMPLING_RATE)    

    return audio_array

def ultravox_audio_input_template(audio_array, sr=SAMPLING_RATE):
    """
        Construct audio input
        
        Args:
            audio_array: audio array
            sr: sampling rate
            
        Returns:
            audio: a dictionary containing audio array and sampling rate
    """
    
    return (audio_array, sr)
    

    

def concat_audio_by_time_limit(grouped_dataset: dict, time_limit=AudioConfig.SEQUENCE_LENGTH_LIMIT):

    # current_audio = []
    # current_length = 0
    # for audio in grouped_dataset["audio"]:
        
    
    
    return grouped_dataset