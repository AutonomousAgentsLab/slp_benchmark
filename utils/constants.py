'''
    This file contains the constants used in the project.
    
    Currently, it contains the following constants:
        - AudioConfig: Contains audio related constants
        - UltraVoxConfig: Contains ultravox related constants
'''
class AudioConfig:
    SAMPLING_RATE = 16000
    DURATION_LIMIT = 30

    SEQUENCE_LENGTH_LIMIT = SAMPLING_RATE * DURATION_LIMIT 
    
    
class UltraVoxConfig:
    MODEL_NAME = "fixie-ai/ultravox-v0_4"
    TEMPERATURE = 0.2
    MAX_TOKENS = 4096
    STOP_TOKEN = None
    AUDIO_COUNT = 1
