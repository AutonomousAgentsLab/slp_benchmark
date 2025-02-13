import subprocess
import os

# Dataset list
dataset_list = [
    "MagicLuke/UltraSuite-UXTD-Audio",
    "MagicLuke/UltraSuite-UPX-Audio",
    "MagicLuke/UltraSuite-UX2020-Audio",
    "MagicLuke/UltraSuite-UXSSD-Audio",
    "MagicLuke/UltraSuite-Cleft-Audio"
]
prompt_version = "v2.4"

# Ensure the logs directory exists
os.makedirs("logs", exist_ok=True)

for dataset in dataset_list:
    print(f"Processing dataset: {dataset}")
    log_file = f"logs/{dataset.replace('/', '_')}.log"
    command = [
        "python", "main.py", 
        "--dataset_name", dataset, 
        "--prompt_version", prompt_version, 
        "--log_file", log_file
    ]
    subprocess.run(command, check=True)