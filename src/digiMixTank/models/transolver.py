import torch
import torch.nn as nn
import torch.nn.functional as F
from .transolver_base import Model as Transolver_Model
from .base_model import BaseModel

    

class Transolver(BaseModel):
    def __init__(
        self,
        in_channels=8,
        out_channels=7,
        base_channels=16,
        cond_dim=2         
    ):

        super().__init__()

        dept = base_channels//5   # to keep model parameters compareable to other baselines
        self.transolver = Transolver_Model(n_hidden=256, 
                                    n_layers=dept, 
                                    space_dim=in_channels+cond_dim,
                                    fun_dim=0,
                                    n_head=8,
                                    mlp_ratio=2, 
                                    out_dim=out_channels,
                                    slice_num=32,
                                    unified_pos=0)

    def forward(self, x):
        """
        coords: [B, N, C]         
        """
        pred = self.transolver.forward((x, None))

        return pred
    
    def predict_batch(self, batch, device):
        x, y = batch
       
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):            
            pred = self.forward(x)

        return (x, pred) 


    def loss(self, batch,  criterion, device):
        x, y = batch
       
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):            
            pred = self.forward(x)
            loss, metrics = criterion( pred, y )                    
        
        return loss, metrics
