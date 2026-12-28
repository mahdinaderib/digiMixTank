import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import BaseModel



class FiLM(nn.Module):
    """
    Feature-wise Linear Modulation
    """

    def __init__(self, cond_dim, num_features):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, num_features * 2),
            nn.GELU(),
            nn.Linear(num_features * 2, num_features * 2)
        )

    def forward(self, x, cond):

        # cond: [B, cond_dim]

        gamma_beta = self.mlp(cond)

        gamma, beta = torch.chunk(gamma_beta, 2, dim=1)

        # reshape for 3D broadcasting
        gamma = gamma[:, :, None, None, None]
        beta  = beta[:, :, None, None, None]
        return gamma * x + beta


class ConvBlock3D(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        cond_dim,
        dropout=0.0
    ):
        super().__init__()

        self.conv1 = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        self.norm1 = nn.InstanceNorm3d(out_channels)

        self.film1 = FiLM(cond_dim, out_channels)

        self.conv2 = nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        self.norm2 = nn.InstanceNorm3d(out_channels)

        self.film2 = FiLM(cond_dim, out_channels)

        self.act = nn.GELU()

        self.dropout = nn.Dropout3d(dropout)

    def forward(self, x, cond):

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.film1(x, cond)
        x = self.act(x)

        x = self.conv2(x)
        x = self.norm2(x)
        x = self.film2(x, cond)
        x = self.act(x)

        x = self.dropout(x)

        return x


class DownBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        cond_dim
    ):
        super().__init__()

        self.conv = ConvBlock3D(
            in_channels,
            out_channels,
            cond_dim
        )

        self.pool = nn.MaxPool3d(kernel_size=2)

    def forward(self, x, cond):

        skip = self.conv(x, cond)

        down = self.pool(skip)

        return skip, down


class UpBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
        cond_dim
    ):
        super().__init__()

        self.up = nn.ConvTranspose3d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.conv = ConvBlock3D(
            out_channels + skip_channels,
            out_channels,
            cond_dim
        )

    def forward(self, x, skip, cond):

        x = self.up(x)

        dz = skip.shape[2] - x.shape[2]
        dy = skip.shape[3] - x.shape[3]
        dx = skip.shape[4] - x.shape[4]

        x = F.pad(
            x,
            [
                dx // 2, dx - dx // 2,
                dy // 2, dy - dy // 2,
                dz // 2, dz - dz // 2
            ]
        )

        x = torch.cat([skip, x], dim=1)

        return self.conv(x, cond)

        

class UNet3D(BaseModel):

    def __init__(
        self,
        in_channels=6,      
        out_channels=7,
        base_channels=32,
        cond_dim=2          
    ):
        super().__init__()

        # Encoder
        self.enc1 = DownBlock(
            in_channels,
            base_channels,
            cond_dim
        )

        self.enc2 = DownBlock(
            base_channels,
            base_channels * 2,
            cond_dim
        )

        self.enc3 = DownBlock(
            base_channels * 2,
            base_channels * 4,
            cond_dim
        )

        # Bottleneck
        self.bottleneck = ConvBlock3D(
            base_channels * 4,
            base_channels * 8,
            cond_dim
        )

        # Decoder
        self.dec3 = UpBlock(
            base_channels * 8,
            base_channels * 4,
            base_channels * 4,
            cond_dim
        )

        self.dec2 = UpBlock(
            base_channels * 4,
            base_channels * 2,
            base_channels * 2,
            cond_dim
        )

        self.dec1 = UpBlock(
            base_channels * 2,
            base_channels,
            base_channels,
            cond_dim
        )

        self.out_conv = nn.Conv3d(
            base_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x, cond):

        """
        x:    [B, C, D, H, W]
        cond: [B, 2]
        """

        s1, x = self.enc1(x, cond)
        s2, x = self.enc2(x, cond)
        s3, x = self.enc3(x, cond)

        x = self.bottleneck(x, cond)

        x = self.dec3(x, s3, cond)
        x = self.dec2(x, s2, cond)
        x = self.dec1(x, s1, cond)

        x = self.out_conv(x)

        return x

    def predict_batch(self, batch, device):
        X, cond, Y = batch
        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        cond = cond.to(device)
        
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            Y_pred = self.forward(X, cond)        

        return (X, cond, Y_pred)


    def loss(self, batch, criterion, device):
        X, cond, Y = batch

        X = X.to(device, non_blocking=True)
        Y = Y.to(device, non_blocking=True)
        cond = cond.to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = self.forward(X, cond)
            fluid_mask = X[:, -1].unsqueeze(1)
            loss, metrics = criterion(
                pred, Y, fluid_mask)	        
            
        return loss, metrics
