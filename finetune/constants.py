LF_PATH = "/dfs/scratch0/sttruong/LLaMA-Factory/scripts"
LF_FINETUNE = (
    "export DISABLE_VERSION_CHECK=1\n" "llamafactory-cli train {train_config}\n"
)
LF_EXPORT_QWEN_OMNI = (
    f"python {LF_PATH}/qwen_omni_merge.py merge_lora "
    "{base_model} "
    "{checkpoint} "
    "--save_path {save_path}\n"
)
LF_EXPORT_OTHER = "llamafactory-cli export {export_config}"


HELM_EVALUTE = """
# Binary Classification
helm-run --run-entries \
    ultra_suite_classification:model={model_name} \
    --suite binary-suite \
    --output-path {evaluation_dir} \
    --disable-cache \
    --max-eval-instances 1000

# ASR Classification
helm-run --run-entries \
    ultra_suite_classification:model={model_name} \
    --suite asr-suite \
    --output-path {evaluation_dir} \
    --disable-cache \
    --max-eval-instances 1000

# ASR Transcription
helm-run --run-entries \
    ultra_suite_asr_transcription:model={model_name} \
    --suite trans-suite \
    --output-path {evaluation_dir} \
    --disable-cache \
    --max-eval-instances 1000

# Type Classification
helm-run --run-entries \
    ultra_suite_classification_breakdown:model={model_name} \
    --suite type-suite \
    --output-path {evaluation_dir} \
    --disable-cache \
    --max-eval-instances 1000

# Symptom Classification
helm-run --run-entries \
    ultra_suite_disorder_symptoms:model={model_name} \
    --suite symp-suite \
    --output-path {evaluation_dir} \
    --disable-cache \
    --max-eval-instances 1000
"""

SYSTEM_PROMPT = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
TRANSCRIPT_GENERATION_PROMPT = (
    "Generate one simple sentence. Return only the sentence and nothing else."
)
NORMAL_SPEECH_GENERATION_PROMPT = "Repeat exactly the following sentence and do not alter it. Return only the sentence and nothing else. The sentence is: {transcript}"
DISORDERED_SPEECH_GENERATION_PROMPT = """Assuming you are a child with speech disordered. {disorder_description} Generate a corresponding transcript with the `{disorder_type} disorder` when the child say: "{transcript}". Return only the transcript text and nothing else."""

DISORDER_DESCRIPTION = {
    "addition": "The children with `addition disorder` will insert of an extra sound into a word.",
    "substitution": "The children with `substitution disorder` will replace a sound in a word with another sound.",
    "omission": "The children with `omission disorder` will leave out a sound in a word.",
    "stuttering": "The children with `stuttering disorder` will repeat a sound or syllable in a word.",
}

# set use audio in video
USE_AUDIO_IN_VIDEO = True
