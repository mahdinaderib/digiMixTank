import os
import sys
import numpy as np
import random
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F


from .basedataset import BaseDataset


class PointsDataset(BaseDataset):
    def __init__(self, files, config, num_samples = 8192,# 16384,
                 compute_stats=False):
        
        super().__init__(files, config, 
                 num_samples = num_samples, 
                 compute_stats=compute_stats,)
        
        if num_samples:
            self.num_samples = num_samples
            self.n_imp_wall = self.num_samples//4
            self.n_internal = self.num_samples-self.n_imp_wall


    def __getitem__(self, idx):
        # Load the dictionary
        data = torch.load(self.files[idx], weights_only=False)


        all_input_names = data["metadata"]["input_channels"]
        all_target_names = data["metadata"]["target_channels"]
        input_indices = [all_input_names.index(c) for c in self.input_channels]
        target_indices = [all_target_names.index(c) for c in self.target_channels]


        x_imp_wall = torch.cat([
                    data["impeller_points_input_array"][:, input_indices],
                    data["wall_points_input_array"][:, input_indices],
                    ], dim=0).to(torch.float32)

        y_imp_wall = torch.cat([
                    data["impeller_points_target_array"][:, target_indices],
                    data["wall_points_target_array"][:, target_indices],
                    ], dim=0).to(torch.float32)

        total_points = x_imp_wall.shape[0]
        # 3. Generate random indices
        if self.num_samples:
            if total_points >  self.n_imp_wall:
                indices = torch.randperm(total_points)[: self.n_imp_wall]
                x_imp_wall = x_imp_wall[indices]
                y_imp_wall = y_imp_wall[indices]


        x_internal = torch.cat([
                    data["internal_cells_input_array"][:, input_indices]
                    ], dim=0).to(torch.float32)

        y_internal = torch.cat([
                    data["internal_cells_target_array"][:, target_indices]
                    ], dim=0).to(torch.float32)

        #8192#4096 
        total_points = x_internal.shape[0]

        # 3. Generate random indices
        if self.num_samples:
            if total_points > self.n_internal:
                indices = torch.randperm(total_points)[:self.n_internal]
                x_internal = x_internal[indices]
                y_internal = y_internal[indices]


        x =torch.cat([
                    x_imp_wall,
                    x_internal
                    ], dim=0).to(torch.float32)      
        y =torch.cat([
                    y_imp_wall,
                    y_internal
                    ], dim=0).to(torch.float32)            
        
        if self.opc_features_handling=="stack":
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
                
        
        if self.x_mean is not None:
            x, y = self.normalize(x, y)  

        return x, y


