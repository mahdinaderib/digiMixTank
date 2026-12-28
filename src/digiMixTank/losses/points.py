import torch
import torch.nn as nn
import torch.nn.functional as F


class PointsLoss(nn.Module):
    def __init__( self,
        target_channels,
        loss_weights_dict=None, ):
        super().__init__()
        self.target_channels = target_channels
        
        if loss_weights_dict:
            self.loss_weights = loss_weights_dict
        else:
            self.loss_weights = {
                "p":1.,
                "nut":1.,
                "k":1.,
                "epsilon":1.,
                "u":1.,
                "v":1.,
                "w":1.,
                "div":0.,
                "grad":0.,
            }

        self.lambda_gradient = self.loss_weights["grad"]
        self.lambda_divergence = self.loss_weights["div"]
        
        self.mse =  torch.nn.MSELoss(reduction='mean')

        # forward() returns the weighted mean over channels. The trainer multiplies
        # the logged losses by this factor so they are on the same scale as
        # VoxelsLoss, which returns the weighted sum.
        self.report_scale = sum(
            float(self.loss_weights[name]) for name in target_channels
            if self.loss_weights[name] > 0
        )


    def forward(self, pred, target):

        total_loss = 0.0
        weight_sum=0.0
        metrics = {}

        for i, name in enumerate(self.target_channels):
            weight = self.loss_weights[name]
            if  weight > 0:

                loss_i = self.mse(
                                pred[:,:, i:i+1],
                                target[:, :, i:i+1],
                                )
                total_loss += weight * loss_i
                weight_sum +=weight
                metrics[name] = loss_i.item()
            else:
                metrics[name] = 0.0

        total_loss /= weight_sum

        metrics["grad"] = 0.0
        metrics["div"] = 0.0
        return total_loss, metrics

