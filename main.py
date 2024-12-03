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

def prep_dataset(dataset):
    """
        Prepare the dataset for ultravox model
    """
    
    def prep_dataset(sample):
        """
            A map function to 
                1. extract the audio array from audio object
                2. resample the audio array from 22050 to 16000
                3. add the sequence length of the audio array to the sample for ease of filtering and concatenation later
                
            Args:
                sample: A sample from the dataset
                
            Returns:
                sample: The sample with the audio array resampled to 16000 and the sequence length of the audio array added
                
        """
        array = np.array(sample["audio"]["array"])
        # print(len(array))
        sample["audio_input"] = librosa.resample(array, orig_sr=22050, target_sr=16000)
        
        sample["sequence_length"] = len(sample["audio_input"])
        # print(sample["sequence_length"])
        return sample

    dataset = dataset.map(prep_dataset, remove_columns=["audio"])
    
    SEQUENCE_LENGTH_LIMIT = 16000 * 30  # Example: 10 seconds for a 16kHz sample rate

    dataset = dataset.filter(lambda x: x["sequence_length"] <= SEQUENCE_LENGTH_LIMIT)
    
    def concatenate_audio(examples):
        """
            A map function to concatenate audio samples from the same speaker up to a certain length limit.
        
            Args:
                examples: A batch of examples from the dataset (in this case the whole dataset)
            
            Returns:
                concatenated_data: A dictionary containing the concatenated audio samples and their sequence
        """
        grouped_data = {}
        # Group data by speaker
        for audio, speaker, seq_len in zip(examples["audio_input"], examples["speaker"], examples["sequence_length"]):
            if speaker not in grouped_data:
                grouped_data[speaker] = {"audio": [], "sequence_length": []}
            grouped_data[speaker]["audio"].append(audio)
            grouped_data[speaker]["sequence_length"].append(seq_len)

        concatenated_data = {"audio": [], "sequence_length": [], "speaker": []}
        # Concatenate audio for each speaker
        for speaker, data in grouped_data.items():
            current_audio = []
            current_length = 0
            for audio, length in zip(data["audio"], data["sequence_length"]):
                if length > SEQUENCE_LENGTH_LIMIT: # Skip long audio
                    print(length)
                    continue
                if current_length + length > SEQUENCE_LENGTH_LIMIT:
                    # Save the current concatenated audio
                    # print("current_length:",current_length)
                    # print("length:",length)
                    concatenated_data["audio"].append(
                        np.concatenate(current_audio) if len(current_audio) > 1 else (current_audio[0] if current_audio else np.array([]))
                        # np.concatenate(current_audio) if len(current_audio) > 1 else ()
                    )
                    concatenated_data["sequence_length"].append(current_length)
                    concatenated_data["speaker"].append(speaker)
                    current_audio = []
                    current_length = 0
                current_audio.append(audio)
                current_length += length
            if current_audio:  # Add any remaining audio
                concatenated_data["audio"].append(
                    np.concatenate(current_audio) if len(current_audio) > 1 else current_audio[0]
                )
                concatenated_data["sequence_length"].append(current_length)
                concatenated_data["speaker"].append(speaker)

        return concatenated_data

    new_dataset = dataset.map(
        concatenate_audio,
        batched=True,
        batch_size=len(dataset),  # Process the entire dataset at once
        remove_columns=["prompt", "age", "audio_input"],  # Remove unnecessary columns
    )

    
    return new_dataset


def init_ultravox(question: str, audio_count: int):
    """
        Initialize ultravox model
        
        Args:
            question: the question to be asked
            audio_count: the number of audio samples to be used
            
        Returns:
            llm: the ultravox model
            prompt: the question in ultravox format
            stop_token_ids: the stop token ids
    """
    model_name = "fixie-ai/ultravox-v0_4"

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

    llm = LLM(model=model_name, 
              limit_mm_per_prompt={"audio": audio_count},
              tensor_parallel_size=torch.cuda.device_count()
              )
    stop_token_ids = None
    return llm, prompt, stop_token_ids

def sample_audio(dataset, audio_count: int):
    """
        Sample first n audio from the dataset
        
        Args:
            dataset: the dataset
            audio_count: the number of audio samples to extract
            
        Returns:
            audio: audio list in the format of ultravox input
    """
    samples = dataset.select(range(audio_count))
    
    audio = []
    
    def extract_audio(sample):
        audio.append((np.array(sample["audio"],dtype=np.float32), 16000))
        
    samples.map(extract_audio)
    
    return audio

def main():

    dataset = load_dataset("MagicLuke/UltraSuite-Cleft-Audio",split="train")

    # dataset = dataset["train"].select(range(500))
    dataset = prep_dataset(dataset)
    
    num_audio = 1
    audio = sample_audio(dataset, num_audio)
    
    mm_data={
        "audio": audio
    }
    
    
    # prompt = "You are a highly experienced Speech-Language Pathologist (SLP). I will provide you with a recording of a child’s speech. Your task is to analyze the recording as an SLP would and provide a clear diagnosis based on your professional expertise. Focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with one of the following definitive outcomes: 'Healthy' (indicating typical speech-language development) or 'Unhealthy' (indicating potential concerns). Please provide a brief explanation for your conclusion."
    prompt = "You are a highly experienced Speech-Language Pathologist (SLP). Your task is to analyze the audio as an SLP would and provide a clear diagnosis based on your professional expertise. Focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with one of the following definitive outcomes: 'Healthy' (indicating typical speech-language development) or 'Unhealthy' (indicating potential concerns). Please provide a brief explanation for your conclusion."
    # prompt = "what the audio is about:"

    # prompt = "what is the audio about?"
    llm, prompt, stop_token_ids = init_ultravox(prompt, num_audio)
    
    sampling_params = SamplingParams(temperature=0.2,
                                    max_tokens=256,
                                    stop_token_ids=stop_token_ids)
    
    input={
        "prompt": prompt,
        "multi_modal_data": mm_data
    }
    
    outputs = llm.generate(input, sampling_params)
    
    for o in outputs:
        generated_text = o.outputs[0].text
        print(generated_text)
    
    



if __name__ == "__main__":
    main()

    