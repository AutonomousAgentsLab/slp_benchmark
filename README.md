# SpeechEval

## 0. Env Set up:
This project uses a Conda environment defined in environment.yml with Python=3.10. To create and activate the environment:
```sh
# Create the environment
conda env create -f environment.yml

# Activate the environment
conda activate SpeechEval
```

Alternatively, if you prefer using pip directly, a requirements.txt file is provided:
```sh
# (Optional) create or activate your own environment, then:
pip install -r requirements.txt
```
## 1. Get model list from huggingface:

We first iterate the models on huggingface. Filter out the model satisfied the following requirement:
1. Has model tag of: any-to-any, audio-text-to-text
2. Has vllm support (test by run `vllm serve MODEL_ID`)
3. Accept audio, text input and output text. (test by run a sample request)

```sh
    cd tools && python get_model_list.py
```