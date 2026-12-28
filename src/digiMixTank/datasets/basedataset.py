import os
import sys
import numpy as np
import random
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)   
    random.seed(seed)


class BaseDataset(Dataset,):
    def __init__(self, files, config, 
                 num_samples = 16384, 
                 compute_stats=False,):

        self.files = files
        self.input_channels = config.models[config.model.type].input_channels
        self.target_channels =  config.models[config.model.type].target_channels
        self.opc_feature_names =  config.models[config.model.type].opc_features
        self.opc_features_handling =  config.models[config.model.type].opc_features_handling

        self.num_samples = num_samples
        self.config = config

        self.x_mean= self.config.data.x_mean 
        self.x_std=  self.config.data.x_std 
        self.y_mean= self.config.data.y_mean
        self.y_std=  self.config.data.y_std 

        # convert ONLY if provided
        if self.x_mean is not None:
            self.x_mean = torch.tensor(self.x_mean, dtype=torch.float32)
        if self.x_std is not None:
            self.x_std  = torch.tensor(self.x_std, dtype=torch.float32)
        if self.y_mean is not None:
            self.y_mean = torch.tensor(self.y_mean, dtype=torch.float32)
        if self.y_std is not None:
            self.y_std  = torch.tensor(self.y_std, dtype=torch.float32)

        if compute_stats:
            self.compute_normalization_stats()        
            self._write_back_to_config()

    def _write_back_to_config(self):
        self.config.data.x_mean = self.x_mean.tolist()
        self.config.data.x_std  = self.x_std.tolist()
        self.config.data.y_mean = self.y_mean.tolist()
        self.config.data.y_std  = self.y_std.tolist()

    def __len__(self):
        return len(self.files)

    def load_sample(self, file):
        data = torch.load(file, weights_only=False)

        all_input_names = data["metadata"]["input_channels"]
        all_target_names = data["metadata"]["target_channels"]

        input_indices = [all_input_names.index(c) for c in self.input_channels if c!="fluid_mask"]
        target_indices = [all_target_names.index(c) for c in self.target_channels]

        x = torch.cat([
            data["impeller_points_input_array"][:, input_indices],
            data["wall_points_input_array"][:, input_indices],
            data["internal_cells_input_array"][:, input_indices]
        ], dim=0).to(torch.float32)

        if self.opc_features_handling == "stack":
            cond = []
            for opc_name in self.opc_feature_names:
                array = torch.tensor(data[opc_name],
                                        dtype=torch.float32)
                if opc_name=="kinematic_viscosity":
                    array = -torch.log10(array + 1e-12)
                cond.append(array)
            cond = torch.stack(cond)            
            cond = cond.expand(x.shape[0], -1)
            x = torch.cat((x, cond), dim=1)
            
        y = torch.cat([
            data["impeller_points_target_array"][:, target_indices],
            data["wall_points_target_array"][:, target_indices],
            data["internal_cells_target_array"][:, target_indices]
        ], dim=0).to(torch.float32)
        
        return x, y


    def compute_normalization_stats(self):

        x_sum = None
        x_sq_sum = None

        y_sum = None
        y_sq_sum = None

        total_points = 0

        for file in self.files:

            x, y = self.load_sample(file)

            if x_sum is None:
                x_sum = torch.zeros(x.shape[1])
                x_sq_sum = torch.zeros(x.shape[1])

                y_sum = torch.zeros(y.shape[1])
                y_sq_sum = torch.zeros(y.shape[1])

            x_sum += x.sum(dim=0)
            x_sq_sum += (x ** 2).sum(dim=0)

            y_sum += y.sum(dim=0)
            y_sq_sum += (y ** 2).sum(dim=0)

            total_points += x.shape[0]

        self.x_mean = x_sum / total_points
        self.y_mean = y_sum / total_points

        self.x_std = torch.sqrt(
            x_sq_sum / total_points - self.x_mean ** 2
        )

        self.y_std = torch.sqrt(
            y_sq_sum / total_points - self.y_mean ** 2
        )

        # avoid divide-by-zero
        self.x_std[self.x_std < 1e-8] = 1.0
        self.y_std[self.y_std < 1e-8] = 1.0

    def normalize(self, x, y):
        if self.x_mean is not None:
            x = x - self.x_mean
        if self.x_std  is not None:
            x = x/self.x_std
        if self.y_mean  is not None:
            y = (y - self.y_mean) 
        if self.y_std  is not None:
            y = y/ self.y_std

        return x, y
    

