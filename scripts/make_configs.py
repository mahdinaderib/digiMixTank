import os
import sys
import argparse
import itertools
from omegaconf import OmegaConf


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a grid of training configs (and a matching sbatch job list) from a base YAML config."
    )
    parser.add_argument("base_config", help="Path to the base YAML config.")
    parser.add_argument(
        "--config-dir",
        default=os.environ.get("JOBS_DIR", "./jobs"),
        help="Directory where generated configs/job files are written "
             "(default: $JOBS_DIR or ./jobs).",
    )
    parser.add_argument("--save-dir", default=None, help="Override model.save_dir.")
    parser.add_argument("--train-dir", default=None, help="Override data.train_dir.")
    parser.add_argument("--eval-dir", default=None, help="Override data.eval_dir.")
    parser.add_argument(
        "--val-size",
        type=int,
        default=0,
        help="Hold out this many training files for validation and generate the "
             "hyperparameter-selection grid (one seed, full training split, "
             "base_channels from the base config).",
    )
    parser.add_argument(
        "--split-seed", type=int, default=0, help="Seed that selects the held-out files."
    )
    parser.add_argument(
        "--jobs-prefix", default="", help="Prefix used for job names / generated job-list filename."
    )
    parser.add_argument(
        "--sbatch-script",
        default="gpu",
        help="Name of the sbatch script to invoke for each job (default: gpu).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    base_config = OmegaConf.load(args.base_config)

    # Only override paths that were explicitly passed in; otherwise keep
    # whatever is already in the base config (e.g. relative defaults).
    if args.save_dir:
        base_config.model.save_dir = args.save_dir
    if args.train_dir:
        base_config.data.train_dir = args.train_dir
    if args.eval_dir:
        base_config.data.eval_dir = args.eval_dir

    base_config.data.val_size = args.val_size
    base_config.data.split_seed = args.split_seed
    split_tag = f"_val{args.val_size}s{args.split_seed}" if args.val_size > 0 else ""

    config_dir = args.config_dir
    jobs_prefix = args.jobs_prefix

    # Define hyperparameters and possible values
    param_grid = {
        "data.train_subset_size": [0.1, 0.25, 0.5, 0.75, 1.0],
        "model.type": ["UNet", "FNO", "Transolver"],
        "model.base_channels": [16, 32],
        "model.seed": [0, 1e3, 1e6],
        "train.lr": [1e-3, 5e-4, 1e-4],
        "train.batch_size": [1, 4, 16],
    }

    if args.val_size > 0:
        param_grid.update({
            "data.train_subset_size": [1.0],
            "model.base_channels": [base_config.model.base_channels],
            "model.seed": [0],
        })

    param_combinations = list(itertools.product(*param_grid.values()))
    print(len(param_combinations))
    os.makedirs(config_dir, exist_ok=True)
    output_dir = "{}/{}".format(config_dir, base_config.project_name)
    os.makedirs(output_dir, exist_ok=True)

    jobs = []
    config_id = 0
    for combination in param_combinations:
        config = base_config.copy()
        OmegaConf.update(config, "job_name", jobs_prefix)
        for key, par in zip(param_grid.keys(), combination):
            OmegaConf.update(config, key, par)

        # keeps the number of params comparable to other baselines
        if config.model.type == "FNO": 
            config.model.base_channels = int(float(config.model.base_channels) * 20.0 / 32.0)
        if config.model.type == "Transolver" and config.model.base_channels == 32:
            config.model.base_channels = 56  

        config.train.save_per = 100
        config.train.epochs = 501
        config.wandb_mode = "online"
        config.data.seed = config.model.seed

        config_filename = (
            f"{config.job_name}_"
            f"{config.model.type}_"
            f"n{config.data.train_subset_size}_"
            f"bc{config.model.base_channels}_"
            f"ms{config.model.seed}_"
            f"ds{config.data.seed}_"
            f"lr{config.train.lr}_"
            f"bs{config.train.batch_size}{split_tag}_.yaml"
        )

        config_path = os.path.join(output_dir, config_filename)
        with open(config_path, "w+") as file:
            OmegaConf.save(config, file)
        job = f"sbatch -J {jobs_prefix}{config_id} {args.sbatch_script} {config_path}\n"
        jobs.append(job)
        print(f"A config saved to {output_dir}/{config_filename}")
        config_id += 1

    jobs_list_path = os.path.join(config_dir, f"jobs_{jobs_prefix}.txt")
    with open(jobs_list_path, "w") as f:
        f.writelines(jobs)
    print(f"Job list saved to {jobs_list_path}")


if __name__ == "__main__":
    main()
