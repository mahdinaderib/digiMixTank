
import os
import sys
import numpy as np
import random
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F


from .basedataset import BaseDataset



class VoxelDataset(BaseDataset):

    def __init__(self, files, config, num_samples = 8192,# 16384,
                 compute_stats=False):
        
        super().__init__(files, config, 
                 num_samples = num_samples, 
                 compute_stats=compute_stats,)
    def normalize(self, Y):

        if self.y_mean  is not None:
            Y = Y - self.y_mean.view(-1, 1, 1, 1)
        if self.y_std  is not None:
            Y = Y / self.y_std.view(-1, 1, 1, 1)
        return Y
    
    def __getitem__(self, idx):
        # Load the dictionary
        data = torch.load(self.files[idx], weights_only=False)

        # 1. Get the list of all channel names stored in the file
        all_input_names = data["metadata"]["input_channels"]
        all_target_names = data["metadata"]["target_channels"]

        # 2. Find the indices for the channels requested in your config
        input_indices = [all_input_names.index(c) for c in self.input_channels]
        target_indices = [all_target_names.index(c) for c in self.target_channels]

        # 3. Slice the tensors using the indices
        # Assumes channel dimension is 0 (e.g., [C, H, W] or [C, D, H, W])
        X = data["input_grid_tensor"][input_indices].float()
        Y = data["target_grid_tensor"][target_indices].float()

        cond = []
        for opc_name in self.opc_feature_names:
            array = torch.tensor(data[opc_name],
                                    dtype=torch.float32)
            if opc_name=="kinematic_viscosity":
                array = -torch.log10(array + 1e-12)
            cond.append(array)

        cond = torch.stack(cond)

        if self.y_mean is not None:
            Y = self.normalize(Y)  
        return X, cond, Y        


