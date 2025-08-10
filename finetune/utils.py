from constants import (
    SYSTEM_PROMPT,
    NORMAL_SPEECH_GENERATION_PROMPT,
    DISORDERED_SPEECH_GENERATION_PROMPT,
    DISORDER_DESCRIPTION,
    USE_AUDIO_IN_VIDEO,
)
from transformers import (
    Qwen2_5OmniForConditionalGeneration,
    Qwen2_5OmniProcessor,
    GenerationConfig,
)
from qwen_omni_utils import process_mm_info
from datasets import load_dataset
from nltk import tokenize
from tqdm import tqdm
import editdistance
import soundfile as sf
import pandas as pd
import random
import re
import os
import json

def load_model(model_name, attn_implementation=None):
    if "qwen2.5-omni" in model_name.lower():
        generation_config = GenerationConfig.from_pretrained(model_name)
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="auto",
            attn_implementation=attn_implementation,
        )
        processor = Qwen2_5OmniProcessor.from_pretrained(model_name)
    else:
        raise ValueError(f"Unsupported model name: {model_name}")
    return generation_config, model, processor


def inference(model, processor, prompts, speaker="Ethan", return_audio=False, **kwargs):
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
    n_input_tokens = inputs.input_ids.shape[1]

    # Inference: Generation of the output text and audio
    if return_audio:
        text_ids, audios = model.generate(
            **inputs,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
            speaker=speaker,
            return_audio=return_audio,
            **kwargs,
        )
    else:
        text_ids = model.generate(
            **inputs,
            use_audio_in_video=USE_AUDIO_IN_VIDEO,
            speaker=speaker,
            return_audio=return_audio,
            **kwargs,
        )

    output_texts = processor.batch_decode(
        text_ids[:, n_input_tokens:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    if return_audio:
        return output_texts, audios.detach().cpu().numpy()

    return output_texts


def save_sound_file(audio, file_path):
    """
    Save the audio data to a file.

    Args:
        audio (np.ndarray): The audio data to save.
        file_path (str): The path where the audio file will be saved.
    """
    sf.write(file_path, audio, samplerate=24000)


def verify_transcript(transcripts):
    """
    Verify and clean up the generated transcripts.

    Args:
        transcripts (list): A list of generated transcripts.

    Returns:
        list: A list of verified transcripts.
    """
    verified = []
    for transcript in transcripts:
        # Simple verification: check if the transcript is not empty
        if transcript.strip():
            list_sents = tokenize.sent_tokenize(
                transcript
            )  # Ensure it can be tokenized
            for sent in list_sents:
                if len(sent.split()) >= 3:
                    verified.append(sent.strip())
                    break
    return verified


def post_process_transcripts(transcripts):
    """
    Post-process the transcripts to remove unnecessary characters and whitespace.

    Args:
        transcripts (list): A list of generated transcripts.

    Returns:
        list: A list of post-processed transcripts.
    """
    processed = []
    for transcript in transcripts:
        # Remove leading/trailing whitespace and ensure it's not empty
        cleaned = transcript.strip()

        # Remove " or ' at the beginning and end
        if cleaned.startswith('"'):
            last_quote_index = cleaned.rfind('"')
            if last_quote_index != -1:
                cleaned = cleaned[1:last_quote_index] + cleaned[last_quote_index + 1 :]
            else:
                cleaned = cleaned[1:]

        elif cleaned.startswith("'"):
            last_quote_index = cleaned.rfind("'")
            if last_quote_index != -1:
                cleaned = cleaned[1:last_quote_index] + cleaned[last_quote_index + 1 :]
            else:
                cleaned = cleaned[1:]

        processed.append(cleaned)
    return processed


def make_disorder_transcript(normal_transcript, disorder_type, error_rate=0.3):
    vowels = "aeiou"
    consonants = "bcdfghjklmnpqrstvwxyz"
    words = normal_transcript.split()
    substitution_map = {}

    # Build a consistent substitution map per sentence
    def apply_substitution(word):
        new_chars = list(word)
        for i, c in enumerate(word):
            cl = c.lower()
            if cl in consonants:
                if cl not in substitution_map:
                    substitute_options = [x for x in consonants if x != cl]
                    substitution_map[cl] = random.choice(substitute_options)
                new_char = substitution_map[cl]
                new_chars[i] = new_char.upper() if c.isupper() else new_char
                break  # only one substitution per word
        return "".join(new_chars)

    def apply_addition(word):
        if len(word) <= 1:
            return word
        # Insert a random vowel somewhere in the word
        insert_pos = random.randint(1, len(word) - 1)
        insert_char = random.choice(vowels)
        return word[:insert_pos] + insert_char + word[insert_pos:]

    def apply_omission(word):
        if len(word) <= 1:
            return word
        # Drop a random character (not punctuation)
        omit_pos = random.randint(0, len(word) - 1)
        return word[:omit_pos] + word[omit_pos + 1 :]

    def apply_stuttering(word):
        # Repeat first phoneme-like unit (simplified to first letter or first consonant-vowel combo)
        match = re.match(r"^([^aeiou]*[aeiou]?)", word, re.IGNORECASE)
        prefix = match.group(0) if match else word[0]
        return f"{prefix}-{prefix}-{word}"

    # Mapping disorder to function
    disorder_fn = {
        "addition": apply_addition,
        "substitution": apply_substitution,
        "omission": apply_omission,
        "stuttering": apply_stuttering,
    }

    if disorder_type not in disorder_fn:
        raise ValueError(f"Unsupported disorder type: {disorder_type}")

    apply_fn = disorder_fn[disorder_type]

    # Apply the disorder randomly across words
    disordered_words = [
        apply_fn(word) if random.random() < error_rate else word for word in words
    ]

    return " ".join(disordered_words)


def add_dataset_config(dataset_name, file_name):
    with open("data/dataset_info.json", "r", encoding="utf-8") as f:
        dataset_info = json.load(f)

    dataset_info.update(
        {
            dataset_name: {
                "file_name": file_name,
                "formatting": "sharegpt",
                "columns": {"messages": "messages", "audios": "audios"},
                "tags": {
                    "role_tag": "role",
                    "content_tag": "content",
                    "user_tag": "user",
                    "assistant_tag": "assistant",
                },
            }
        }
    )

    with open("data/dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)


def create_data_file(
    dataset_name,
    normal_transcripts,
    normal_audio_paths,
    disordered_original_transcripts,
    disordered_audio_paths,
    disordered_types,
    data_dir="data",
):
    """
    Create a data file for the given dataset name and transcripts.

    Args:
        dataset_name (str): The name of the dataset
        normal_transcripts (list): List of normal speech transcripts.
        normal_audios (list): List of normal speech audio file paths.
        disordered_audios (list): List of disordered speech audio file paths.
        data_dir (str): The directory where the dataset will be saved.
    """
    # Save transcripts to a file
    list_samples = []

    for i, transcript in enumerate(normal_transcripts):
        if normal_audio_paths[i] == "":
            continue

        wav_path = os.path.join(dataset_name, f"normal_speech_{i}.wav")
        list_samples.append(
            {
                "messages": [
                    {
                        "content": "<audio>Transcribe this sound into text. If the speech is disordered, please mark the words with an asterisk.",
                        "role": "user",
                    },
                    {"content": transcript, "role": "assistant"},
                ],
                "audios": [wav_path],
            }
        )
        list_samples.append(
            {
                "messages": [
                    {
                        "content": (
                            "<audio>Assess the speech for signs of typical development or potential speech-language disorder. "
                            "Return one of the following options: 'typically_developing', 'substitution', 'omission', 'addition' "
                            "or 'stuttering'. Do not return anything else."
                        ),
                        "role": "user",
                    },
                    {"content": "typically_developing", "role": "assistant"},
                ],
                "audios": [wav_path],
            }
        )

        list_samples.append(
            {
                "messages": [
                    {
                        "content": (
                            "<audio>Assess the speech for signs of typical development or potential speech-language disorder. "
                            "Return one of the following options: 'typically_developing', 'articulation', "
                            "or 'phonological'. Do not return anything else."
                        ),
                        "role": "user",
                    },
                    {"content": "typically_developing", "role": "assistant"},
                ],
                "audios": [wav_path],
            }
        )

    for i, transcript in enumerate(disordered_original_transcripts):
        if disordered_audio_paths[i] == "":
            continue

        # Add disorder to the transcript
        transcript = " ".join(word + "*" for word in transcript.split(" "))

        wav_path = os.path.join(dataset_name, f"disordered_speech_{i}.wav")
        list_samples.append(
            {
                "messages": [
                    {
                        "content": "<audio>Transcribe this sound into text. If the speech is disordered, please mark the words with an asterisk.",
                        "role": "user",
                    },
                    {"content": transcript, "role": "assistant"},
                ],
                "audios": [wav_path],
            }
        )

        list_samples.append(
            {
                "messages": [
                    {
                        "content": (
                            "<audio>Assess the speech for signs of typical development or potential speech-language disorder. "
                            "Return one of the following options: 'typically_developing', 'substitution', 'omission', 'addition' "
                            "or 'stuttering'. Do not return anything else."
                        ),
                        "role": "user",
                    },
                    {"content": disordered_types[i], "role": "assistant"},
                ],
                "audios": [wav_path],
            }
        )

        if disordered_types[i] in ["substitution", "omission"]:
            disordered_type = "articulation"
        elif disordered_types[i] in ["addition", "stuttering"]:
            disordered_type = "phonological"
        else:
            raise ValueError(f"Unsupported disorder type: {disordered_types[i]}")

        list_samples.append(
            {
                "messages": [
                    {
                        "content": (
                            "<audio>Assess the speech for signs of typical development or potential speech-language disorder. "
                            "Return one of the following options: 'typically_developing', 'articulation', "
                            "or 'phonological'. Do not return anything else."
                        ),
                        "role": "user",
                    },
                    {"content": disordered_type, "role": "assistant"},
                ],
                "audios": [wav_path],
            }
        )

    with open(f"{data_dir}/{dataset_name}.json", "w", encoding="utf-8") as f:
        json.dump(list_samples, f, ensure_ascii=False, indent=2)


def create_dataset(model_name, num_samples, data_dir="data", iteration=0, seed=42):
    """
    Create a dataset for the given model name and number of samples.

    Args:
        model_name (str): The name of the model.
        num_samples (int): The number of samples to create.

    Returns:
        str: The path to the created dataset.
    """
    # Create the dataset directory
    dataset_name = (
        f"{model_name.split('/')[-1].lower()}_dataset_{num_samples}_iter{iteration}"
    )
    data_dir = os.path.join(data_dir, dataset_name)
    if os.path.exists(f"{data_dir}/{dataset_name}.json"):
        print(f"Dataset {dataset_name} already exists. Skipping creation.")

        # Add dataset configuration
        add_dataset_config(dataset_name, f"{dataset_name}/{dataset_name}.json")

        return dataset_name
    else:
        print(f"Creating dataset {dataset_name}...")
        os.makedirs(data_dir, exist_ok=True)

    # Load the model and processor
    generation_config, model, processor = load_model(model_name)

    # Define prompts and disorder types
    list_of_disorder_types = list(DISORDER_DESCRIPTION.keys())
    list_speakers = ["Chelsie", "Ethan"]
    trial = 1

    # Generate normal speech transcripts
    random.seed(seed)
    tatoeba_dataset = load_dataset(
        "Helsinki-NLP/tatoeba_mt",
        language_pair="eng-eng",
        split="validation",
        trust_remote_code=True,
    )
    normal_transcripts = random.choices(tatoeba_dataset["sourceString"], k=num_samples)
    normal_transcripts = verify_transcript(normal_transcripts)

    # Generate normal speech audios
    normal_audios = []
    for transcript in tqdm(normal_transcripts, desc="Generating normal speech audios"):
        speaker = random.choice(list_speakers)
        has_correct_audio = False
        for _ in range(trial):  # Retry up to 5 times to ensure transcript matches
            dc_transcript, audio = inference(
                model,
                processor,
                prompts=[NORMAL_SPEECH_GENERATION_PROMPT.format(transcript=transcript)],
                speaker=speaker,
                num_return_sequences=1,
                do_sample=False,
                max_new_tokens=32,
                return_audio=True,
                generation_config=generation_config,
            )
            dc_transcript = post_process_transcripts(dc_transcript)
            if dc_transcript[0].strip().lower() == transcript.strip().lower():
                normal_audios.append(audio)
                has_correct_audio = True
                break

        if not has_correct_audio:
            normal_audios.append(None)

    # Save normal speech audios
    normal_audio_paths = []
    for i, audio in enumerate(normal_audios):
        if audio is None:
            print(f"Warning: Audio for transcript {i} is None, skipping save.")
            normal_audio_paths.append("")
            continue
        audio_file_path = os.path.join(data_dir, f"normal_speech_{i}.wav")
        save_sound_file(audio, audio_file_path)
        normal_audio_paths.append(f"normal_speech_{i}.wav")

    # Save normal transcripts to a CSV file
    normal_transcripts_df = pd.DataFrame(
        {"transcript": normal_transcripts, "audio": normal_audio_paths}
    )
    normal_transcripts_df.to_csv(
        f"{data_dir}/{dataset_name}_normal_transcripts.csv", index=False
    )

    # Generate disordered speech transcripts
    disordered_transcripts, disordered_original_transcripts, disordered_audios, disordered_types = [], [], [], []
    for transcript in tqdm(
        normal_transcripts, desc="Generating disordered speech audios"
    ):
        speaker = random.choice(list_speakers)
        disorder_type = random.choice(list_of_disorder_types)
        dc_transcripts, audios = inference(
            model,
            processor,
            prompts=[
                DISORDERED_SPEECH_GENERATION_PROMPT.format(
                    disorder_description=DISORDER_DESCRIPTION[disorder_type],
                    disorder_type=disorder_type,
                    transcript=transcript,
                )
            ],
            speaker=speaker,
            num_return_sequences=1,
            do_sample=True,
            max_new_tokens=32,
            return_audio=True,
        )
        dc_transcripts = post_process_transcripts(dc_transcripts)
        diff_count = editdistance.eval(dc_transcripts[0].strip().lower(), transcript.strip().lower())
        if diff_count > 0 and diff_count <= 10:
            disordered_transcripts.append(dc_transcripts[0])
            disordered_original_transcripts.append(transcript)
            disordered_audios.append(audios)
            disordered_types.append(disorder_type)
        else:
            # If the disordered transcript is the same as the normal one, retry
            for _ in range(10):  # Retry up to 10 times
                disordered_transcript = make_disorder_transcript(
                    transcript, disorder_type
                )
                if disordered_transcript.strip().lower() != transcript.strip().lower():
                    disordered_transcripts.append(disordered_transcript)
                    disordered_original_transcripts.append(transcript)
                    disordered_types.append(disorder_type)
                    break
                else:
                    disorder_type = random.choice(list_of_disorder_types)

            has_correct_audio = False
            for _ in range(trial):  # Retry up to 5 times to ensure transcript matches
                dc_transcript, audio = inference(
                    model,
                    processor,
                    prompts=[
                        NORMAL_SPEECH_GENERATION_PROMPT.format(
                            transcript=disordered_transcript
                        )
                    ],
                    speaker=speaker,
                    num_return_sequences=1,
                    do_sample=False,
                    max_new_tokens=32,
                    return_audio=True,
                    generation_config=generation_config,
                )
                dc_transcript = post_process_transcripts(dc_transcript)
                if dc_transcript[0].strip().lower() == disordered_transcript.strip().lower():
                    disordered_audios.append(audio)
                    has_correct_audio = True
                    break

            if not has_correct_audio:
                disordered_audios.append(None)

    # Save disordered speech audios
    disordered_audio_paths = []
    for i, audio in enumerate(disordered_audios):
        if audio is None:
            print(
                f"Warning: Audio for disordered transcript {i} is None, skipping save."
            )
            disordered_audio_paths.append("")
            continue
        audio_file_path = os.path.join(data_dir, f"disordered_speech_{i}.wav")
        save_sound_file(audio, audio_file_path)
        disordered_audio_paths.append(f"disordered_speech_{i}.wav")

    # Save disordered transcripts to a CSV file
    disordered_transcripts_df = pd.DataFrame(
        {
            "transcript": disordered_transcripts,
            "original_transcript": disordered_original_transcripts,
            "disorder_type": disordered_types,
            "audio": disordered_audio_paths,
        }
    )
    disordered_transcripts_df.to_csv(
        f"{data_dir}/{dataset_name}_disordered_transcripts.csv", index=False
    )

    # Create the final dataset file
    create_data_file(
        dataset_name,
        normal_transcripts,
        normal_audio_paths,
        disordered_original_transcripts,
        disordered_audio_paths,
        disordered_types,
        data_dir=data_dir,
    )

    # Add dataset configuration
    add_dataset_config(dataset_name, f"{dataset_name}/{dataset_name}.json")

    return dataset_name
