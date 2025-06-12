from constants import (
    SYSTEM_PROMPT,
    TRANSCRIPT_GENERATION_PROMPT,
    SPEECH_GENERATION_PROMPT,
    DISORDER_DESCRIPTION,
    USE_AUDIO_IN_VIDEO,
)
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info
import soundfile as sf
import random


def load_model(model_name, attn_implementation="flash_attention_2"):
    if "qwen2.5-omni" in model_name.lower():
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
            attn_implementation=attn_implementation,
        )

        processor = Qwen2_5OmniProcessor.from_pretrained(model_name)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
    return model, processor


def inference(model, processor, prompts, speaker="Ethan", **kwargs):
    """
    Perform inference using the model and processor.

    Args:
        model: The loaded model.
        processor: The processor for the model.
        prompts (list): A list of input prompts for inference.
        speaker (str): The speaker's name or identifier.

    Returns:
        str: The generated output from the model.
    """

    conversations = []
    for prompt in prompts:
        conversation = [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": SYSTEM_PROMPT},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        conversations.append(conversation)

    # Preparation for inference
    input_texts = processor.apply_chat_template(
        conversations, add_generation_prompt=True, tokenize=False
    )
    audios, images, videos = process_mm_info(
        conversations, use_audio_in_video=USE_AUDIO_IN_VIDEO
    )
    inputs = processor(
        text=input_texts,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=USE_AUDIO_IN_VIDEO,
    )
    inputs = inputs.to(model.device).to(model.dtype)

    # Inference: Generation of the output text and audio
    text_ids, audios = model.generate(
        **inputs, use_audio_in_video=USE_AUDIO_IN_VIDEO, speaker=speaker, **kwargs
    )

    output_texts = processor.batch_decode(
        text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )

    return output_texts, audios


def save_sound_file(audio, file_path):
    """
    Save the audio data to a file.

    Args:
        audio (np.ndarray): The audio data to save.
        file_path (str): The path where the audio file will be saved.
    """
    sf.write(file_path, audio, samplerate=24000)


def create_dataset(model_name, num_samples, batch_size=32):
    """
    Create a dataset for the given model name and number of samples.

    Args:
        model_name (str): The name of the model.
        num_samples (int): The number of samples to create.

    Returns:
        str: The path to the created dataset.
    """

    model, processor = load_model(model_name)

    list_of_disorder_types = list(DISORDER_DESCRIPTION.keys())
    num_disorder_types = len(list_of_disorder_types)

    list_speakers = ["Chelsie", "Ethan"]

    # Randomly select disorder types for each sample
    disorder_types = [
        list_of_disorder_types[i % num_disorder_types] for i in range(num_samples)
    ]

    normal_transcripts, normal_audios = [], []
    breakpoint()
    for speaker in list_speakers:
        transcripts, audios = inference(
            model,
            processor,
            prompts=[TRANSCRIPT_GENERATION_PROMPT],
            speaker=speaker,
            num_return_sequences=num_samples,
            do_sample=True,
            max_new_tokens=32,
        )
        normal_transcripts.extend(transcripts)
        normal_audios.extend(audios)

    speech_generation_prompts = [
        SPEECH_GENERATION_PROMPT.format(
            disorder_description=DISORDER_DESCRIPTION[disorder_type],
            disorder_type=disorder_type,
            transcript=transcript,
        )
        for disorder_type, transcript in zip(disorder_types, normal_transcripts)
    ]
    disorderd_transcripts, disorder_audios = [], []

    # inference for disordered speech by batch
    for i in range(0, num_samples, batch_size):
        batch_prompts = speech_generation_prompts[i : i + batch_size]
        speaker = random.choice(list_speakers)
        transcripts, audios = inference(
            model,
            processor,
            prompts=batch_prompts,
            speaker=speaker,
            num_return_sequences=1,
            do_sample=False,
            max_new_tokens=32,
        )
        disorderd_transcripts.extend(transcripts)
        disorder_audios.extend(audios)

    # Placeholder for dataset creation logic
    # In a real implementation, this function would create or load a dataset
    # based on the model name and number of samples.
    dataset_path = f"datasets/{model_name}_dataset_{num_samples}.json"

    # Simulate dataset creation
    with open(dataset_path, "w", encoding="utf-8") as f:
        f.write(f"Dataset for {model_name} with {num_samples} samples.")

    return dataset_path
