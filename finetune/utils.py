from constants import (
    SYSTEM_PROMPT,
    NORMAL_SPEECH_GENERATION_PROMPT,
    DISORDERED_SPEECH_GENERATION_PROMPT,
    DISORDER_DESCRIPTION,
    USE_AUDIO_IN_VIDEO,
    SAMPLE_RATE,
    VERIFICATION_PROMPT,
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
import pyworld as pw
import numpy as np
import librosa
import tempfile
from scipy.signal import butter, lfilter, sosfilt


def get_temp_file_path(suffix=".wav"):
    temp_dir = tempfile.gettempdir()
    filename = next(tempfile._get_candidate_names()) + suffix
    return os.path.join(temp_dir, filename)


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


def inference(
    model, processor, prompts, audios=[], speaker="Ethan", return_audio=False, **kwargs
):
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
    for idx, prompt in enumerate(prompts):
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
        try:
            if len(audios) > idx and audios[idx] is not None:
                conversation[1]["content"].insert(
                    0, {"type": "audio", "audio": audios[idx]}
                )
        except Exception as e:
            print(f"Error processing audio for prompt {idx}: {e}")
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
    sf.write(file_path, audio, samplerate=SAMPLE_RATE)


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


def verify_speech(transcript, audio, label, model, processor, generation_config):
    """
    Verify the speech by checking if the transcript matches the audio.

    Args:
        transcript (str): The transcript to verify.
        audio_path (str): The path to the audio file.
        label (str): The expected label for the transcript.

    Returns:
        bool: True if the transcript matches the audio, False otherwise.
    """
    audio_path = get_temp_file_path(suffix=".wav")
    save_sound_file(audio, audio_path)
    label_words = label.split("_")
    output = inference(
        model,
        processor,
        prompts=[VERIFICATION_PROMPT.format(words=transcript)],
        audios=[audio_path],
        num_return_sequences=1,
        do_sample=False,
        max_new_tokens=8,
        return_audio=False,
        generation_config=generation_config,
    )
    if all([word.lower() in output[0].strip().lower() for word in label_words]):
        return True

    return False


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
        return word[:insert_pos] + " " + insert_char + " " + word[insert_pos:]

    def apply_omission(word):
        if len(word) <= 1:
            return word
        # Drop a random character (not punctuation)
        omit_pos = random.randint(0, len(word) - 1)
        num_omitted = random.randint(1, 3)  # Omit 1 or 2 characters
        return word[:omit_pos] + " " + word[omit_pos + num_omitted :]

    def apply_stuttering(word):
        # Repeat first phoneme-like unit (simplified to first letter or first consonant-vowel combo)
        match = re.match(r"^([^aeiou]*[aeiou]?)", word, re.IGNORECASE)
        prefix = match.group(0) if match else word[0]
        words = [prefix] * random.randint(1, 5) + [word]
        return " ".join(words)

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
                        "content": (
                            "<audio>You are a highly experienced Speech-Language Pathologist (SLP). "
                            "An audio recording of a child’s voice will be provided. "
                            "Based on your expertise transcribe the child's speech into text. Try to understand what the child is expected to say. "
                            "If the speech is disordered, please mark the words with an asterisk."
                        ),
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
                            "<audio>You are a highly experienced Speech-Language Pathologist (SLP). "
                            "An audio recording of a child’s voice will be provided. "
                            f"The child is attempting to say: \"{transcript}\". "
                            "Based on your professional expertise, analyze the child’s speech production in the recording to determine whether it indicates a potential speech-language disorder (addition, substitution, omission, stuttering). "
                            "Respond with one of the following labels only: `speech_disorder`, `typically_developing`. "
                            "Do not include any explanation or additional text in your response."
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
                            "<audio>You are a highly experienced Speech-Language Pathologist (SLP). "
                            "An audio recording of a child’s voice will be provided. "
                            f"The child is attempting to say: \"{transcript}\". "
                            "Assess the speech for signs of typical development or potential speech-language disorder. "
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
                            "<audio>You are a highly experienced Speech-Language Pathologist (SLP). "
                            "An audio recording of a child’s voice will be provided. "
                            f"The child is attempting to say: \"{transcript}\". "
                            "Assess the speech for signs of typical development or potential speech-language disorder. "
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
                            "<audio>You are a highly experienced Speech-Language Pathologist (SLP). "
                            "An audio recording of a child’s voice will be provided. "
                            f"The child is attempting to say: \"{transcript}\". "
                            "Based on your professional expertise, analyze the child’s speech production in the recording to determine whether it indicates a potential speech-language disorder (addition, substitution, omission, stuttering). "
                            "Respond with one of the following labels only: `speech_disorder`, `typically_developing`. "
                            "Do not include any explanation or additional text in your response."
                        ),
                        "role": "user",
                    },
                    {"content": "speech_disorder", "role": "assistant"},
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
    genders = {"Chelsie": "female", "Ethan": "male"}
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
                audio = adult_to_child_voice(audio, gender=genders[speaker])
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
    (
        disordered_transcripts,
        disordered_original_transcripts,
        disordered_audios,
        disordered_types,
    ) = ([], [], [], [])
    for transcript in tqdm(
        normal_transcripts, desc="Generating disordered speech audios"
    ):
        speaker = random.choice(list_speakers)
        disorder_type = random.choice(list_of_disorder_types)
        dc_transcripts, audio = inference(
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
        diff_count = editdistance.eval(
            dc_transcripts[0].strip().lower(), transcript.strip().lower()
        )
        audio = adult_to_child_voice(audio, gender=genders[speaker])
        audio_verified = verify_speech(
            transcript.strip().lower(),
            audio,
            "speech_disorder",
            model,
            processor,
            generation_config,
        )
        if diff_count > 0 and diff_count <= 20 and audio_verified:
            disordered_transcripts.append(dc_transcripts[0])
            disordered_original_transcripts.append(transcript)
            disordered_audios.append(audio)
            disordered_types.append(disorder_type)
        else:
            # If the disordered transcript is the same as the normal one, retry
            for _ in range(10):  # Retry up to 10 times
                disordered_transcript = make_disorder_transcript(
                    transcript, disorder_type, error_rate=0.5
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
                if (
                    dc_transcript[0].strip().lower()
                    == disordered_transcript.strip().lower()
                ):
                    audio = adult_to_child_voice(audio, gender=genders[speaker])
                    audio_verified = verify_speech(
                        transcript.strip().lower(),
                        audio,
                        "speech_disorder",
                        model,
                        processor,
                        generation_config,
                    )
                    if not audio_verified:
                        continue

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


def butter_bandpass(lowcut, highcut, fs, order=4):
    nyquist = fs / 2
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype="band")
    return b, a


def butter_highpass(cutoff, sr, order=4):
    nyq = 0.5 * sr
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype="high", analog=False)
    return b, a


def apply_eq(y, sr, gender):
    """Apply high-pass filter at 200 Hz."""
    # High-pass filter at 200 Hz
    b, a = butter_highpass(200, sr, order=4)
    filtered = lfilter(b, a, y)
    return filtered


def add_breathiness(y, sr, level=0.02):
    """Add light breathiness by mixing filtered white noise."""
    noise = np.random.randn(len(y))
    b, a = butter_bandpass(3000, 8000, sr, order=4)
    breath = lfilter(b, a, noise)
    return y + (breath * level)


def dynamic_pitch_modulation(y, sr, semitone_range=0.5, segment_length=0.2):
    """Small random pitch changes every few hundred ms."""
    n_samples = len(y)
    seg_size = int(segment_length * sr)
    output = np.zeros_like(y)
    for start in range(0, n_samples, seg_size):
        end = min(start + seg_size, n_samples)
        pitch_shift_amt = np.random.uniform(-semitone_range, semitone_range)
        shifted = librosa.effects.pitch_shift(
            y[start:end], sr=sr, n_steps=pitch_shift_amt
        )
        output[start:end] = shifted[: end - start]
    return output


def design_peaking_eq(f0, Q, gain_db, sr):
    """Design a peaking EQ filter (second-order section)."""
    # Convert gain in dB to linear
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    alpha = np.sin(w0) / (2 * Q)

    b0 = 1 + alpha * A
    b1 = -2 * np.cos(w0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha / A

    # Normalize
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1, a1 / a0, a2 / a0])

    # Convert to SOS format for stability
    from scipy.signal import tf2sos

    sos = tf2sos(b, a)
    return sos


def apply_3band_eq(y, sr):
    # 100 Hz: +1 dB, Q=1
    sos1 = design_peaking_eq(100, Q=1, gain_db=1, sr=sr)
    # 900 Hz: -7 dB, Q=1
    sos2 = design_peaking_eq(900, Q=1, gain_db=-7, sr=sr)
    # 2500 Hz: -10 dB, Q=1
    sos3 = design_peaking_eq(2500, Q=1, gain_db=-10, sr=sr)

    # Apply sequentially
    y_eq = sosfilt(sos1, y)
    y_eq = sosfilt(sos2, y_eq)
    y_eq = sosfilt(sos3, y_eq)
    return y_eq


def adult_to_child_voice(input_sound, gender):
    """
    Convert adult voice to child-like voice using pitch + formant shift.

    Parameters:
        input_sound (str): Path to input sound file.
        output_wav (str): Path to save output WAV file.
        gender (str): 'male' or 'female'
    """
    if random.random() < 0.5:
        return input_sound

    # Load audio
    x = apply_3band_eq(input_sound, sr=SAMPLE_RATE)
    if x.ndim > 1:  # Convert stereo to mono
        x = np.mean(x, axis=1)

    # WORLD analysis
    f0, timeaxis = pw.harvest(x, SAMPLE_RATE)  # Fundamental frequency
    sp = pw.cheaptrick(x, f0, timeaxis, SAMPLE_RATE)  # Spectral envelope
    ap = pw.d4c(x, f0, timeaxis, SAMPLE_RATE)  # Aperiodicity

    # Define pitch & formant scaling
    if gender.lower() == "male":
        pitch_scale = random.uniform(1.7, 1.9)  # Shift pitch higher
    elif gender.lower() == "female":
        pitch_scale = random.uniform(1.2, 1.4)
    else:
        raise ValueError("gender must be 'male' or 'female'")

    # Apply pitch shift
    f0 *= pitch_scale

    # WORLD synthesis
    y = pw.synthesize(f0, sp, ap, SAMPLE_RATE)

    # Step 1: Dynamic pitch modulation
    # y = dynamic_pitch_modulation(y, SAMPLE_RATE)

    # Step 2: Spectral EQ (reduce lows, boost highs)
    y = apply_eq(y, SAMPLE_RATE, gender)

    # Step 3: Add breathiness
    # y = add_breathiness(y, SAMPLE_RATE, level=random.uniform(0, 5e-4))

    # Step 4: Speed up tempo (slightly)
    y = librosa.effects.time_stretch(y, rate=random.uniform(1.1, 1.2))

    # Normalize to avoid clipping
    # y = y / np.max(np.abs(y) + 1e-6)

    return y
