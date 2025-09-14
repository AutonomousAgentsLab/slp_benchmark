
import argparse
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor


if __name__ == "__main__":   
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--hub_model_id", type=str, default="")
    args = parser.parse_args()
    
    # default: Load the model on the available device(s)
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(args.model_path, torch_dtype="auto", device_map="cpu")
    processor = Qwen2_5OmniProcessor.from_pretrained(args.model_path)

    # Push to the Hub
    model.push_to_hub(args.hub_model_id, use_auth_token=True)
    processor.push_to_hub(args.hub_model_id, use_auth_token=True)