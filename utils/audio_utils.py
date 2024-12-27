import logging
from utils.constants import AudioConfig
# Create a logger for this module
logger = logging.getLogger(__name__)
import numpy as np
import librosa
from datasets import Dataset, Audio

SAMPLING_RATE = AudioConfig.SAMPLING_RATE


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
    

def concat_audio_by_time_limit(audio_dataset: Dataset):
    """
        Concatenate audio samples from the same speaker up to a certain length limit.

        Args:
            audio_dataset: A dataset containing key (audio, trans)

        Returns:
            concat_audio_dataset: A dataset containing concatenated audio samples
    """
    
    # raise NotImplementedError("concat_audio_by_speaker function is not implemented yet")
    
    concat_audio_dataset = {
        "audio": [],
        "trans": []
    }
    current_audio = []
    current_length = 0
    current_trans = ""
    
    for audio, trans in zip(audio_dataset["audio"], audio_dataset["trans"]):
        audio_array = audio["array"]
        length = len(audio_array)
        if length > AudioConfig.SEQUENCE_LENGTH_LIMIT:
            logger.warning(f'long audio clip detected with file name {audio["path"]}. Skipping...')
            continue
        if current_length + length > AudioConfig.SEQUENCE_LENGTH_LIMIT:
            concat_audio = np.concatenate(current_audio)
            audio_obj = {
                "array": concat_audio,
                "sampling_rate": AudioConfig.SAMPLING_RATE
            }
            
            
            concat_audio_dataset["audio"].append(audio_obj)
            concat_audio_dataset["trans"].append(current_trans)
        
            current_audio = []
            current_length = 0
            current_trans = ""
            
        current_audio.append(audio_array)
        current_length += length
        current_trans += "," + trans
        
    if current_audio: # Add any remaining audio
        concat_audio = np.concatenate(current_audio)
        audio_obj = {
            "array": concat_audio,
            "sampling_rate": AudioConfig.SAMPLING_RATE
        }
        
        concat_audio_dataset["audio"].append(audio_obj)
        concat_audio_dataset["trans"].append(current_trans)
        
    
    concat_audio_dataset = Dataset.from_dict(concat_audio_dataset)
    concat_audio_dataset = concat_audio_dataset.cast_column("audio", Audio())
    
    return concat_audio_dataset
            
    