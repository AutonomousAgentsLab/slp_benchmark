import subprocess
import time
import requests
import json
import base64
import torch
from openai import OpenAI
import os, threading

GLOBAL_LOG_FILE = "vllm_serve_console.txt"

# Initialize or clear the global log file at the start
if not os.path.exists(GLOBAL_LOG_FILE):
    with open(GLOBAL_LOG_FILE, "w", encoding="utf-8") as f:
        f.write("=== vLLM Server Global Log ===\n")

def stream_output(pipe, pipe_name, stop_event):
    """Reads subprocess output and writes to global log, exits when stopped."""
    with open(GLOBAL_LOG_FILE, "a", encoding="utf-8") as log_file:
        for line in iter(pipe.readline, ''):
            if stop_event.is_set():
                break  # Exit if stop_event is triggered
            log_line = f"{pipe_name}: {line.strip()}"
            # print(log_line)
            log_file.write(log_line + "\n")
    pipe.close()
    

class ServerStartError(Exception):
    """Custom exception for server startup failures."""
    pass

class ServerResponseError(Exception):
    """Custom exception for server response failures."""
    pass

def start_server(model_name, num_gpus, timeout=600, host="localhost", port=8000):
    """Starts the vLLM server, tracks its output, and ensures successful startup."""
    cmd = [
        "vllm", "serve", model_name,
        "--host", host,
        "--port", str(port),
        "--tensor-parallel-size", str(num_gpus),
        "--trust-remote-code"
        
    ]
    url = f"http://{host}:{port}"
    
    with open(GLOBAL_LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(f"\n=== Starting server for model: {model_name} ===\n")
        log_file.write(f"Command: {' '.join(cmd)}\n")
        
    process = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
    )
    
    # Event to signal threads to stop
    stop_event = threading.Event()

    # Start threads to stream stdout and stderr
    stdout_thread = threading.Thread(target=stream_output, args=(process.stdout, "STDOUT", stop_event))
    stderr_thread = threading.Thread(target=stream_output, args=(process.stderr, "STDERR", stop_event))
    stdout_thread.start()
    stderr_thread.start()

    start_time = time.time()
    
    # Check server readiness by hitting /v1/models.
    while True:
        # If the process has crashed/terminated, capture its error and raise.
        # if process.poll() is not None:
        #     full_error = process.stderr.read().strip()
        #     raise ServerStartError(f"Failed to start vLLM server:\n{full_error}")
        
        if process.poll() is not None:
            full_error = ""
            try:
                if process.stderr and not process.stderr.closed:
                    full_error = process.stderr.read().strip()
            except ValueError:
                full_error = "stderr was closed before reading."
            raise ServerStartError(f"Failed to start vLLM server:\n{full_error}")

        # Try a health-check request.
        try:
            response = requests.get(f"{url}/v1/models") 
            if response.status_code == 200:
                print(f"Server for '{model_name}' is successfully started at {url}!")
                
                ## Terminate the printing thread
                stop_event.set()
                
                return process, stdout_thread, stderr_thread, stop_event

            
        except requests.exceptions.RequestException:
            pass  # The server may not be up yet
        
        # Timeout if needed
        if time.time() - start_time > timeout:
            raise ServerStartError(
                f"Server did not become ready within {timeout} seconds."
            )
        
        time.sleep(1)

def stop_server(process, stdout_thread, stderr_thread, stop_event):
    """Gracefully terminates the server and associated threads."""
    print("Stopping server and cleaning up...")

    # 1. Terminate the subprocess
    process.terminate()
    process.wait()

    # 2. Signal threads to stop
    stop_event.set()

    # 3. Ensure threads have finished
    stdout_thread.join()
    stderr_thread.join()

    print("Server stopped and threads cleaned up.")


def send_request(model, audio_path="alloy.wav", url="http://localhost:8000", api_key="EMPTY"):
    """Sends a single chat request with audio+text using OpenAI API format."""
    client = OpenAI(base_url=f"{url}/v1", api_key=api_key)
    
    try:
        # Convert audio to base64
        with open(audio_path, "rb") as f:
            audio_data = f.read()
        audio_base64 = base64.b64encode(audio_data).decode("utf-8")

        # Attempt inference
        chat_completion_from_base64 = client.chat.completions.create(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this audio?"},
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": audio_base64,
                            "format": "wav"
                        }
                    },
                ],
            }],
            model=model,
            max_completion_tokens=64,
        )
        # Extract model's response
        return chat_completion_from_base64.choices[0].message.content
    
    except Exception as e:
        # Could be a ServerResponseError or a request exception from openai lib
        raise ServerResponseError(f"Request to model '{model}' failed: {e}")


def get_huggingface_model_list(label):
    """Fetches models from Hugging Face API with a given label (pipeline tag)."""
    HF_API_URL = "https://huggingface.co/api/models"
    HEADERS = {"Authorization": "Bearer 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"}  # Replace with your token
    
    all_models = []
    limit = 1000
    skip = 0

    while True:
        params = {
            "filter": label,
            "full": "False",
            "config": "False",
            "limit": limit,
            "skip": skip
        }

        response = requests.get(HF_API_URL, headers=HEADERS, params=params)
        if response.status_code != 200:
            print(f"Error fetching models: {response.status_code}")
            break

        batch = response.json()
        if not batch:
            break
        
        all_models.extend(batch)
        skip += limit
        print(f"Fetched {len(batch)} models, total so far: {len(all_models)}")

    print(f"Total models retrieved: {len(all_models)}")
    model_id_list = [model["id"] for model in all_models]
    return model_id_list


def main():
    
    HOST="localhost" # Replace with your preferred host
    PORT=8000 # Replace with your preferred port
    
    labels = ["audio-text-to-text", "any-to-any"]
    # labels = ["audio-text-to-text"]
    NUM_GPUS = torch.cuda.device_count()
    # We will store all results here
    results = []

    for label in labels:
        model_list = get_huggingface_model_list(label)

        for model_id in model_list:
            # model_id = "Qwen/Qwen2-Audio-7B-Instruct"
            print(f"\n=== Processing model: {model_id} ===")
            # A dict to record the status and outcome for this model
            result_dict = {
                "model_id": model_id,
                "status": None,        # "load_fail", "modality_fail", or "success"
                "error_message": None, # If there's an error
                "response": None       # The actual text response if successful
            }

            # 1) Try to start the server
            try:
                process, stdout_thread, stderr_thread, stop_event  = start_server(model_id, num_gpus=NUM_GPUS, host=HOST, port=PORT)
            except ServerStartError as e:
                # Server could not start (case #1)
                print(f"Cannot load model '{model_id}': {e}")
                result_dict["status"] = "load_fail"
                result_dict["error_message"] = str(e)
                results.append(result_dict)
                continue  # Move on to the next model

            # 2) If loading succeeded, we try the request
            try:
                # Give a brief moment for the server to get fully ready
                time.sleep(2)
                output_text = send_request(model_id)
                # If we get here, the model processed the request (case #3)
                print(f"Model '{model_id}' response:\n{output_text}\n")
                print("Model passed the test and will be added to list")
                result_dict["status"] = "success"
                result_dict["response"] = output_text
            except ServerResponseError as e:
                # Server loaded, but it couldn’t handle audio+text => (case #2)
                print(f"Model '{model_id}' could not process audio+text: {e}")
                result_dict["status"] = "model_fail"
                result_dict["error_message"] = str(e)
            except Exception as e:
                # Catch any other unexpected error
                print(f"Unexpected error for model '{model_id}': {e}")
                result_dict["status"] = "other_fail"
                result_dict["error_message"] = str(e)
            
            # Always terminate the server
            stop_server(process, stdout_thread, stderr_thread, stop_event)

            # process.terminate()
            # process.wait()
            
            # Record the result
            results.append(result_dict)
    
    # After processing all models, save the results to a JSON file
    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n=== All done! Results saved to 'results.json' ===")

if __name__ == "__main__":
    main()

