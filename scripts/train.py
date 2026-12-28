import os
import sys
import numpy as np
import random
import torch
from torch.utils.data import DataLoader, Subset
from pathlib import Path
from omegaconf import OmegaConf
import wandb

from digiMixTank.models import MODEL_REGISTRY
from digiMixTank.datasets import DATASET_REGISTRY
from digiMixTank.losses import LOSS_REGISTRY
from digiMixTank.datasets.basedataset import  set_seed
from digiMixTank.datasets.splits import resolve_splits, save_split


def load_and_train(config):
    #  1. load Training data
    ## 1.1  list the training and validation files (see datasets/splits.py)
    train_files, val_files = resolve_splits(config)
    
    model_type = config.model.type
    dataset_class = config.models[model_type]["dataset"]
    Dataset = DATASET_REGISTRY[dataset_class]
    
    train_dataset = Dataset(train_files, 
                            config,
                            compute_stats=True,
                            )

    ## 1.2 Determine how many samples to use
    subset_prop = config.data.get('train_subset_size', 1.0) # Default to 100%
    num_train = len(train_dataset)
    num_subset = int(num_train * subset_prop)

    ## 1.3 Generate indices (using a seed for reproducibility!)
    indices = np.arange(num_train)
    set_seed(config.data.seed)
    rng = np.random.default_rng(config.data.seed)
    rng.shuffle(indices) # This shuffles the list of indices randomly
    subset_indices = indices[:num_subset] # Now you take a random subset

    ## 1.4 Create the subset and  pass it to the loader
    train_subset = Subset(train_dataset, subset_indices)
    train_loader = DataLoader(
        train_subset, # Use subset here
        batch_size=config.train.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True
    )


    #  2. load Validation data (eval_dir unless data.val_size > 0)
    val_dataset = Dataset(val_files, 
                        config,
                        compute_stats=False,
                          )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True
    )

    # 3. initiate logging
    val_size = int(config.data.get("val_size", 0))
    # Keeps runs on a validation split from overwriting runs on the full training set.
    split_tag = f"_val{val_size}s{config.data.get('split_seed', 0)}" if val_size > 0 else ""
    model_name = (
        f"{config.job_name}_"
        f"{config.model.type}_"
        f"n{config.data.train_subset_size}_"
        f"bc{config.model.base_channels}_"
        f"ms{config.model.seed}_"
        f"ds{config.data.seed}_"
        f"lr{config.train.lr}_"
        f"bs{config.train.batch_size}"
        f"{split_tag}")
       
    if config.wandb_mode == 'online':
        if config.wandb_mode == 'online':
            wandb.init(project=config.project_name, name=model_name,
                    config = OmegaConf.to_container(config, resolve=True),)

    # 4. build the model and the loss
    input_channels = list(config.models[model_type].input_channels)
    target_channels = list(config.models[model_type].target_channels)
    set_seed(config.model.seed)
    model = MODEL_REGISTRY[model_type]["model"](
        in_channels=len(input_channels),
        out_channels=len(target_channels),
        base_channels=config.model.base_channels
    ).to(device)
    
    loss_class = LOSS_REGISTRY[config.models[config.model.type]["loss"]]
    criterion = loss_class(target_channels, 
                            config.model.loss_weights)

    # 5. setup a model dir
    model.name = model_name
    model.dir = os.path.join(config.model.save_dir, config.project_name, 
                             model_name)
    if not os.path.exists(model.dir):
        os.makedirs(model.dir)  
    model.count_parameters()

    if config.train.save:
        with open(os.path.join(model.dir,"config.yaml"), 'w+') as file:
            OmegaConf.save(config, file)
        if val_size > 0:
            save_split(os.path.join(model.dir, "split.json"), config,
                       [train_files[i] for i in subset_indices], val_files)
    # 6. Train
    trainer =  MODEL_REGISTRY[config.model.type]["trainer"]
    trainer(
            model,
            train_loader,
            val_loader,
            criterion,
            epochs=config.train.epochs,
            lr=config.train.lr,
            save_per=config.train.save_per,
            device=device
        )

    # 7. close hte logging
    if config.wandb_mode == 'online':
        wandb.finish()      

    return model_name


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(device)
    config = OmegaConf.load(sys.argv[1])
    model_name = load_and_train(config)
    print(model_name)

    # import digiMixTank.evaluate.predict as predict
    # predict.main(model_name, device)

