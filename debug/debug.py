import transformers
from transformers import AutoModel
import librosa
from datasets import load_dataset


def main():
    # load dataset
    dataset = load_dataset("MagicLuke/UltraSuite-Cleft-Audio")
    
    dataset = dataset["train"].select(range(10)) # only select part of the dataset
    
    def dataset_prep(sample):
        # extract the audio array by sr=16000
        input_values = sample["audio"]["array"]
        
        # change sample rate from 22050 to 16000
        input_values = librosa.resample(input_values, orig_sr=22050, target_sr=16000)
        
        sample["input_values"] = input_values
        
        return sample

    dataset = dataset.map(dataset_prep, remove_columns=["audio"])

    ############################
    
    model_name= "fixie-ai/ultravox-v0_4_1-llama-3_1-8b"
    model = AutoModel.from_pretrained(model_name,trust_remote_code=True)
    
    
    ############################
    
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model.config.text_model_id or model.config.text_config._name_or_path,
        trust_remote_code=True
    )
    audio_processor = transformers.AutoProcessor.from_pretrained(
        model.config.audio_model_id or model.config.audio_config._name_or_path,
        trust_remote_code=True
    )
    
    from src.ultravox_processing import UltravoxProcessor
    # Note: the UltravoxProcessor is a custom processor that combines the audio and text processors
    #   which depend on two file in src folder
    
    processor = UltravoxProcessor(
        audio_processor=audio_processor,
        tokenizer=tokenizer,
        stack_factor=model.config.stack_factor,
    )

    ############################
    # Apply the processor to text
    
    prompt = "You are a highly experienced Speech-Language Pathologist (SLP). I will provide you with a recording of a child’s speech. Your task is to analyze the recording as an SLP would and provide a clear diagnosis based on your professional expertise. Focus on identifying whether the child's speech indicates typical development or signs of a speech-language disorder. Conclude your analysis with one of the following definitive outcomes: 'Healthy' (indicating typical speech-language development) or 'Unhealthy' (indicating potential concerns). Please provide a brief explanation for your conclusion."
    turns = [
    {
        "role": "system",
        "content": prompt
    },
    ]
    text = processor.tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False)

    ############################
    # Apply the processor to audio
    # TODO: concatenate more audio
    audio = dataset[0]["input_values"]
    
    input = processor(
        text=text,
        audio=audio,
        sampling_rate=16000,
    )
    
    if "audio_values" in input:
        input["audio_values"] = input["audio_values"].to(model.dtype)
    
    ############################
    
    input_len = input["input_ids"].shape[1]
    temperature = None
    temperature = temperature or None
    do_sample = temperature is not None

    terminators = [tokenizer.eos_token_id]
    if "<|eot_id|>" in tokenizer.added_tokens_encoder:
        terminators.append(tokenizer.convert_tokens_to_ids("<|eot_id|>"))
        
    model.to("cuda"); input.to("cuda")
    
    original_output = model.generate(
        **input,
        do_sample=do_sample,
        temperature=temperature,
        max_new_tokens=30,
        repetition_penalty=1.1,
        eos_token_id=terminators
    )
    # print(original_output[0][input_len:])
    
    # Decode the output
    answer = tokenizer.decode(original_output[0][input_len:], skip_special_tokens=True)
    print(answer)
    return 0

if __name__ == "__main__":
    main()