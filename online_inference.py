"""A example script to run online inference with vLLM"""
import argparse
import base64
from openai import OpenAI

def send_request(model, audio_path, url, api_key):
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
        generated_response = chat_completion_from_base64.choices[0].message.content
        print("Model response:", generated_response)
        return generated_response
    
    except Exception as e:
        print(f"Error: {e}")

def main():
    parser = argparse.ArgumentParser(description="Run online inference with vLLM.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-Audio-7B-Instruct", help="Name of the model to use.")
    parser.add_argument("--audio_path", type=str, default="audio/alloy.wav", help="Path to the input audio file.")
    parser.add_argument("--url", type=str, default="http://localhost:8000", help="Base URL of the vLLM server.")
    parser.add_argument("--api_key", type=str, default="EMPTY", help="API key for authentication.")

    args = parser.parse_args()

    send_request(model=args.model_name, audio_path=args.audio_path, url=args.url, api_key=args.api_key)

if __name__ == "__main__":
    main()
