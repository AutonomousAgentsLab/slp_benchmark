import os
import argparse
import yaml

from datetime import datetime
from constants import LF_FINETUNE, HELM_EVALUTE
from utils import create_dataset


def main(args):
    # Set environment variables
    os.environ["DISABLE_VERSION_CHECK"] = "1"

    # Get number of available GPUs
    num_gpus = (
        os.environ.get("CUDA_VISIBLE_DEVICES", "").count(",") + 1
        if os.environ.get("CUDA_VISIBLE_DEVICES")
        else 0
    )
    if num_gpus == 0:
        raise RuntimeError("Please set CUDA_VISIBLE_DEVICES.")

    current_model_name = args.model_name
    current_dataset = None
    current_adapter_name = None
    current_finetune_config = None
    current_export_config = None

    for iter in range(args.niteration):
        print(
            f"Starting finetuning iteration {iter + 1} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

        # Prepare dataset
        current_dataset = create_dataset(
            model_name=current_model_name,
            num_samples=args.nsample,
        )

        # Read the training and export configurations
        train_config = yaml.safe_load(
            open(args.train_config, "r", encoding="utf-8"))
        export_config = yaml.safe_load(
            open(args.export_config, "r", encoding="utf-8"))

        # Update configurations with command line arguments
        train_config["model_name_or_path"] = current_model_name
        train_config["dataset"] = current_dataset
        train_config["max_samples"] = args.nsample
        train_config["output_dir"] = f"{args.finetuning_dir}/iter_{iter + 1}/ckpts"
        train_config["per_device_train_batch_size"] = min(
            args.batch_size // num_gpus, 4
        )
        train_config["gradient_accumulation_steps"] = max(
            1,
            args.batch_size // (
                train_config["per_device_train_batch_size"] * num_gpus),
        )
        current_adapter_name = train_config["output_dir"]

        # Update export configuration
        export_config["model_name_or_path"] = current_model_name
        export_config["adapter_name_or_path"] = current_adapter_name
        export_config["export_dir"] = f"{args.finetuning_dir}/iter_{iter + 1}/model"
        current_model_name = export_config["export_dir"]

        # Save the updated configurations back to the files
        current_finetune_config = "configs/finetune_iter_{}.yaml".format(iter)
        current_export_config = "configs/export_iter_{}.yaml".format(iter)
        with open(current_finetune_config, "w", encoding="utf-8") as f:
            yaml.safe_dump(train_config, f, default_flow_style=False)
        with open(current_export_config, "w", encoding="utf-8") as f:
            yaml.safe_dump(export_config, f, default_flow_style=False)

        # Log the current configuration
        print(f"Using model: {args.model_name}")
        print(f"Using dataset: {args.dataset}")
        print(f"Evaluation directory: {args.evaluation_dir}")
        print(f"Finetuning directory: {args.finetuning_dir}")
        print(f"Number of samples per iteration: {args.nsample}")
        print(
            f"Finetuning iteration {iter + 1} started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        # Log the training configuration
        print(f"Training configuration: {current_finetune_config}")
        print(f"Export configuration: {current_export_config}")
        # Log the environment variables
        print(f"Environment variables set for iteration {iter + 1}:")
        print(f"MODEL_NAME: {os.environ['MODEL_NAME']}")
        print(f"DATASET: {os.environ['DATASET']}")
        print(f"EVALUATION_DIR: {os.environ['EVALUATION_DIR']}")
        print(f"FINETUNING_DIR: {os.environ['FINETUNING_DIR']}")
        print(f"NSAMPLE: {os.environ['NSAMPLE']}")

        # Log the finetuning command
        print(
            f"Running finetuning command: {LF_FINETUNE.format(train_config=current_finetune_config, export_config=current_export_config)}"
        )
        # Run finetuning command
        os.system(
            LF_FINETUNE.format(
                train_config=current_finetune_config,
                export_config=current_export_config,
            )
        )

        # Log the finetuning completion
        print(
            f"Finetuning completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Log the evaluation command
        print(
            f"Running evaluation command: {HELM_EVALUTE.format(evaluation_dir=f'{args.evaluation_dir}/iter_{iter + 1}', finetuning_dir=f'{args.finetuning_dir}/iter_{iter + 1}')}"
        )

        # Run evaluation command
        os.system(
            HELM_EVALUTE.format(
                model_name=current_model_name,
                evaluation_dir=f"{args.evaluation_dir}/iter_{iter + 1}",
            )
        )

        # Log the evaluation completion
        print(
            f"Evaluation completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run finetuning with LlamaFactory CLI."
    )
    parser.add_argument(
        "--train_config",
        type=str,
        required=True,
        default="./configs/base_finetune.yaml",
        help="Path to the training configuration file.",
    )
    parser.add_argument(
        "--export_config",
        type=str,
        required=True,
        default="./configs/base_export.yaml",
        help="Path to the export configuration file.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen/Qwen2.5-Omni-3B",
        help="Name of the model to finetune.",
    )
    parser.add_argument(
        "--evaluation_dir",
        type=str,
        default="./evaluation_results",
        help="Directory to save evaluation results.",
    )
    parser.add_argument(
        "--finetuning_dir",
        type=str,
        default="./finetuning_results",
        help="Directory to save finetuning results.",
    )
    parser.add_argument(
        "--niteration",
        type=int,
        default=5,
        help="Number of finetuning iterations to perform.",
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size for training."
    )
    parser.add_argument(
        "--nsample",
        type=int,
        default=1000,
        help="Number of samples to use for each finetuning iteration.",
    )
    args = parser.parse_args()

    # Ensure directories exist
    os.makedirs(args.evaluation_dir, exist_ok=True)
    os.makedirs(args.finetuning_dir, exist_ok=True)

    # Run the main function
    main(args)
