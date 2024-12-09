import logging
from utils.constants import AudioConfig
# Create a logger for this module
logger = logging.getLogger(__name__)

import librosa

SAMPLING_RATE = AudioConfig.SAMPLING_RATE

def _resample(audio_arrary, orig_sr, target_sr=SAMPLING_RATE):
    """
        Resample audio
        
        Args:
            audio: dataset Audio object, which contains keys "array" and "sampling_rate" at least
            
        Returns:
            audio: same dataset Audio object with resampled audio array
    """
    
    audio_arrary = librosa.resample(audio_arrary, orig_sr=orig_sr, target_sr=target_sr)
    
    return audio_arrary

def extract_and_resample_audio(sample):
    audio_array = sample["array"]
    sampling_rate = sample["sampling_rate"]
    
    audio_array = librosa.resample(audio_array, orig_sr=sampling_rate, target_sr=SAMPLING_RATE)    

    return audio_array 
    
def extract_and_resample_audio_map(sample):
    
    sampling_rate = sample["audio"]["sampling_rate"]
    
    sample["audio"]["array"]= librosa.resample(sample["audio"]["array"], orig_sr=sampling_rate, target_sr=SAMPLING_RATE)    
    sample["audio"]["sampling_rate"] = SAMPLING_RATE
    
    return sample
    
def construct_audio(sample):
    """
        Construct audio input
        
        Args:
            sample: one sample from the datasets dataset item
            
        Returns:
            audio (audio_array, sampling_rate): a tuple of audio array and sampling rate
    """
    
    audio_array = sample["audio"]["array"]
    sampling_rate = sample["audio"]["sampling_rate"]
    
    audio_array = librosa.resample(audio_array, orig_sr=sampling_rate, target_sr=SAMPLING_RATE)    

    return (audio_array, SAMPLING_RATE)


def audio_concate(dataset):
    """

    """
    
    AUDIO_LENGTH_LIMIT = 16000*30
    
    
    
    
    return new_dataset