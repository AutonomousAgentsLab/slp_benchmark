
from transformers import AutoTokenizer

def _get_ultravox_prompt(audio_count: int, question: str):
    """
        Get ultravox prompt
        
        Args:
            audio_count: number of audio clips
            question: the question to be asked
            
        Returns:
            prompt: ultravox prompt
    """
    model_name = "fixie-ai/ultravox-v0_3"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    messages = [{
        'role':
        'user',
        'content':
        "<|reserved_special_token_0|>\n" * audio_count + question
    }]
    prompt = tokenizer.apply_chat_template(messages,
                                           tokenize=False,
                                           add_generation_prompt=True)
    
    return prompt

def ultravox_input_template(audio:list, question: str)->dict:
    """
        Create ultravox input template
        
        Args:
            audio: audio list in the format of ultravox input
            question: the question to be asked
            
        Returns:
            ultravox_input: ultravox input
    """
    
    audio_count = len(audio)
    
    prompt = _get_ultravox_prompt(audio_count, question)
    
    mm_data = {
        "audio": audio
    }
    
    ultravox_input = {
        "prompt": prompt,
        "multi_modal_data": mm_data
    }
    
    return ultravox_input

