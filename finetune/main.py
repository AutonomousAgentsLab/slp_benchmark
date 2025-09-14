import os
import argparse
import yaml

from copy import deepcopy
from datetime import datetime
from constants import LF_FINETUNE, LF_EXPORT_QWEN_OMNI, LF_EXPORT_OTHER, HELM_EVALUTE
from utils import create_dataset


def add_helm_model(
    new_model,
    base_model,
):
    model_deployments = yaml.safe_load(
        open("prod_env/model_deployments.yaml", "r", encoding="utf-8")
    )
    model_metadata = yaml.safe_load(
        open("prod_env/model_metadata.yaml", "r", encoding="utf-8")
    )

    # model_deployments.yaml
    base_model_info = None
    del_idx = None
    for idx, model in enumerate(model_deployments["model_deployments"]):
        if model["model_name"].lower() == base_model.lower():
            base_model_info = model

        if model["model_name"].lower() == new_model.lower():
            del_idx = idx

    if not base_model_info:
        raise ValueError(f"Base model {base_model} not found in model_deployments.yaml")

    if del_idx is not None:
        del model_deployments["model_deployments"][del_idx]

    new_model_info = deepcopy(base_model_info)
    new_model_info["name"] = f"huggingface/{new_model.replace('/', '_')}"
    new_model_info["model_name"] = new_model

    # Save the new model deployment
    model_deployments["model_deployments"].append(new_model_info)
    with open("prod_env/model_deployments.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(model_deployments, f, default_flow_style=False)

    # model_metadata.yaml
    base_model_metadata = None
    del_idx = None
    for idx, model in enumerate(model_metadata["models"]):
        if model["name"].lower() == base_model.lower():
            base_model_metadata = model

        if model["name"].lower() == new_model.lower():
            del_idx = idx

    if not base_model_metadata:
        raise ValueError(f"Base model {base_model} not found in model_metadata.yaml")

    if del_idx is not None:
        del model_metadata["models"][del_idx]

    new_model_metadata = deepcopy(base_model_metadata)
    new_model_metadata["name"] = new_model
    new_model_metadata["display_name"] += f" ({new_model.split('/')[-1]})"

    # Save the new model metadata
    model_metadata["models"].append(new_model_metadata)
    with open("prod_env/model_metadata.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(model_metadata, f, default_flow_style=False)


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

    is_qwen_omni = args.model_name.lower().startswith("qwen/qwen2.5-omni")
    short_model_name = args.model_name.split("/")[-1].lower()
    current_model_name = args.model_name
    current_dataset = None
    current_adapter_name = None
    current_finetune_config = None
    current_export_config = None

    # Run initial evaluation
    # Log the evaluation command
    print(
        f"Running first evaluation command: {HELM_EVALUTE.format(evaluation_dir=f'{args.evaluation_dir}/{short_model_name.lower()}', model_name=current_model_name)}"
    )

    # Run evaluation command
    if os.path.exists(f"{args.evaluation_dir}/{short_model_name}"):
        print(
            f"Evaluation directory {args.evaluation_dir}/{short_model_name} already exists. Skipping initial evaluation."
        )
    else:
        os.system(
            HELM_EVALUTE.format(
                model_name=current_model_name.lower(),
                evaluation_dir=f"{args.evaluation_dir}/{short_model_name}",
            )
        )

    # Log the evaluation completion
    print(f"Evaluation completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    for iter in range(args.niteration):
        print(
            f"Starting finetuning iteration {iter + 1} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

        # Prepare dataset
        current_dataset = create_dataset(
            model_name=current_model_name,
            num_samples=args.nsample,
            iteration=iter,
            seed=iter + 42,
        )

        # Read the training and export configurations
        train_config = yaml.safe_load(open(args.train_config, "r", encoding="utf-8"))
        export_config = yaml.safe_load(open(args.export_config, "r", encoding="utf-8"))

        # Update configurations with command line arguments
        train_config["model_name_or_path"] = current_model_name
        train_config["dataset"] = current_dataset
        train_config["max_samples"] = args.nsample * 10  # Both male and female speech
        train_config["output_dir"] = (
            f"{args.finetuning_dir}/{short_model_name}-iter_{iter + 1}/ckpts"
        )
        train_config["per_device_train_batch_size"] = min(
            args.batch_size // num_gpus, 4
        )
        train_config["gradient_accumulation_steps"] = max(
            1,
            args.batch_size // (train_config["per_device_train_batch_size"] * num_gpus),
        )
        current_adapter_name = train_config["output_dir"]

        # Update export configuration
        export_config["model_name_or_path"] = current_model_name
        export_config["adapter_name_or_path"] = current_adapter_name
        export_config["export_dir"] = (
            f"{args.finetuning_dir}/{short_model_name}-iter_{iter + 1}"
        )
        current_model_name = export_config["export_dir"]

        # Save the updated configurations back to the files
        current_finetune_config = "configs/finetune_iter_{}.yaml".format(iter)
        current_export_config = "configs/export_iter_{}.yaml".format(iter)
        with open(current_finetune_config, "w", encoding="utf-8") as f:
            yaml.safe_dump(train_config, f, default_flow_style=False)
        with open(current_export_config, "w", encoding="utf-8") as f:
            yaml.safe_dump(export_config, f, default_flow_style=False)

        # Log the current configuration
        print(f"Using model: {current_model_name}")
        print(f"Using dataset: {current_dataset}")
        print(f"Evaluation directory: {args.evaluation_dir}")
        print(f"Finetuning directory: {args.finetuning_dir}")
        print(f"Number of samples per iteration: {args.nsample}")
        print(
            f"Finetuning iteration {iter + 1} started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        # Log the training configuration
        print(f"Training configuration: {current_finetune_config}")
        print(f"Export configuration: {current_export_config}")

        # Log the finetuning command
        print(
            f"Running finetuning command: {LF_FINETUNE.format(train_config=current_finetune_config, export_config=current_export_config)}"
        )
        # Run finetuning command
        if os.path.exists(f"{args.finetuning_dir}/{short_model_name}-iter_{iter + 1}"):
            print(
                f"Finetuning directory {args.finetuning_dir}/{short_model_name}-iter_{iter + 1} already exists. Skipping finetuning."
            )
        else:
            os.system(
                LF_FINETUNE.format(
                    train_config=current_finetune_config,
                )
            )
            if is_qwen_omni:
                os.system(
                    LF_EXPORT_QWEN_OMNI.format(
                        base_model=export_config["model_name_or_path"],
                        checkpoint=export_config["adapter_name_or_path"],
                        save_path=export_config["export_dir"],
                    )
                )
                if not os.path.exists(f"{export_config['export_dir']}/spk_dict.pt"):
                    # Download the speaker dictionary if it does not exist
                    print(
                        "Downloading speaker dictionary for Qwen Omni model to export directory."
                    )
                    os.system(
                        f"wget https://huggingface.co/Qwen/Qwen2.5-Omni-7B/resolve/main/spk_dict.pt -P {export_config['export_dir']}"
                    )
            else:
                os.system(LF_EXPORT_OTHER.format(export_config=current_export_config))

        # Log the finetuning completion
        print(f"Finetuning completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Log the evaluation command
        print(
            f"Running evaluation command: {HELM_EVALUTE.format(evaluation_dir=f'{args.evaluation_dir}/{short_model_name}-iter_{iter + 1}', model_name=current_model_name)}"
        )

        # Add evaluation model to HELM
        add_helm_model(
            new_model=export_config["export_dir"], base_model=args.model_name
        )

        # Run evaluation command
        if os.path.exists(f"{args.evaluation_dir}/{short_model_name}-iter_{iter + 1}"):
            print(
                f"Evaluation directory {args.evaluation_dir}/{short_model_name}-iter_{iter + 1} already exists. Skipping evaluation."
            )
        else:
            os.system(
                HELM_EVALUTE.format(
                    model_name=current_model_name,
                    evaluation_dir=f"{args.evaluation_dir}/{short_model_name}-iter_{iter + 1}",
                )
            )

        # Log the evaluation completion
        print(f"Evaluation completed at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run finetuning with LlamaFactory CLI."
    )
    parser.add_argument(
        "--train_config",
        type=str,
        default="configs/base_finetune.yaml",
        help="Path to the training configuration file.",
    )
    parser.add_argument(
        "--export_config",
        type=str,
        default="configs/base_export.yaml",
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
        default="evaluation_results",
        help="Directory to save evaluation results.",
    )
    parser.add_argument(
        "--finetuning_dir",
        type=str,
        default="finetuning_results",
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
