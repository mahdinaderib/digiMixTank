import torch
import torch.nn as nn
import torch.nn.functional as F


def divergence_loss(u, v, w):

    dudx = u[:, :, 1:, :, :] - u[:, :, :-1, :, :]
    dvdy = v[:, :, :, 1:, :] - v[:, :, :, :-1, :]
    dwdz = w[:, :, :, :, 1:] - w[:, :, :, :, :-1]

    min_x = min(dudx.shape[2], dvdy.shape[2], dwdz.shape[2])
    min_y = min(dudx.shape[3], dvdy.shape[3], dwdz.shape[3])
    min_z = min(dudx.shape[4], dvdy.shape[4], dwdz.shape[4])

    dudx = dudx[:, :, :min_x, :min_y, :min_z]
    dvdy = dvdy[:, :, :min_x, :min_y, :min_z]
    dwdz = dwdz[:, :, :min_x, :min_y, :min_z]

    div = dudx + dvdy + dwdz

    return (div ** 2).mean()


def gradient_loss(pred, target):

    dx_pred = pred[:, :, 1:] - pred[:, :, :-1]
    dx_true = target[:, :, 1:] - target[:, :, :-1]

    dy_pred = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dy_true = target[:, :, :, 1:] - target[:, :, :, :-1]

    dz_pred = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
    dz_true = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]

    loss_x = F.l1_loss(dx_pred, dx_true)
    loss_y = F.l1_loss(dy_pred, dy_true)
    loss_z = F.l1_loss(dz_pred, dz_true)

    return loss_x + loss_y + loss_z

    
class VoxelsLoss(nn.Module):

    def __init__(
        self,
        target_channels,
        loss_weights_dict=None,
    ):
        """
        channels:
        [p, nut, k, epsilon, u, v, w]

        channel_weights:
            relative importance of each channel

        use_channel_losses:
            binary mask enabling/disabling channels
        """

        super().__init__()

        n_channels = 7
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

    def masked_l1(self, pred, target, mask):
        err = torch.abs(pred - target)
        err = err * mask
        return err.sum() / (mask.sum() + 1e-8)

    def masked_l2(self, pred, target, mask):
        err = (pred - target)**2
        err = err * mask
        return err.sum() / (mask.sum() + 1e-8)


    def forward(self, pred, target, fluid_mask):
        total_loss = 0.0

        metrics = {}

        # total_loss = self.masked_l2(pred, target, fluid_mask)
        for i, name in enumerate(self.target_channels):
            weight = self.loss_weights[name]
            if  weight > 0:
                loss_i = self.masked_l2(
                                pred[:, i:i+1],
                                target[:, i:i+1],
                                fluid_mask
                                )
                total_loss += weight * loss_i
                metrics[name] = loss_i.item()
            else:
                metrics[name] = 0.0

        if self.lambda_gradient > 0:
            grad_loss = gradient_loss(
                pred * fluid_mask,
                target * fluid_mask
            )

            total_loss += (
                self.lambda_gradient * grad_loss
            )

            metrics["grad"] = grad_loss.item()

        else:
            metrics["grad"] = 0.0

        if self.lambda_divergence > 0:

            idx_u = self.target_channels.index("u")
            idx_v = self.target_channels.index("v")
            idx_w = self.target_channels.index("w")
            u = pred[:, idx_u : idx_u + 1]
            v = pred[:, idx_v : idx_v + 1]
            w = pred[:, idx_w : idx_w + 1]

            div_loss = divergence_loss(u, v, w)

            total_loss += (
                self.lambda_divergence * div_loss
            )

            metrics["div"] = div_loss.item()
        else:
            metrics["div"] = 0.0


        return total_loss, metrics

