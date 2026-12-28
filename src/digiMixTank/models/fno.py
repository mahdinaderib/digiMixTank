import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_model import BaseModel
from .unet import FiLM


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


class SpectralConv3D(nn.Module):
    def __init__(self, in_channels, out_channels,
                 modes1, modes2, modes3):

        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.modes1 = modes1
        self.modes2 = modes2
        self.modes3 = modes3

        scale = 1 / (in_channels * out_channels)

        self.weights = nn.Parameter(
            scale * torch.rand(
                in_channels,
                out_channels,
                modes1,
                modes2,
                modes3,
                dtype=torch.cfloat
            )
        )

    def compl_mul3d(self, input, weights):
        return torch.einsum(
            "bixyz,ioxyz->boxyz",
            input,
            weights
        )

    def forward(self, x):

        batchsize = x.shape[0]

        # FFT
        x = x.to(torch.float32)
        x_ft = torch.fft.rfftn(x, dim=[-2, -1])        

        # output tensor in Fourier domain
        out_ft = torch.zeros(
            batchsize,
            self.out_channels,
            x.size(-3),
            x.size(-2),
            x.size(-1)//2 + 1,
            dtype=torch.cfloat,
            device=x.device
        )

        # low-frequency modes only
        out_ft[:, :, :self.modes1,
                     :self.modes2,
                     :self.modes3] = self.compl_mul3d(
            x_ft[:, :, :self.modes1,
                         :self.modes2,
                         :self.modes3],
            self.weights
        )

        # inverse FFT
        x = torch.fft.irfftn(
            out_ft,
            s=x.shape[-3:]
        )

        return x
    

class FNOBlock3D(nn.Module):

    def __init__(self, width, modes, cond_dim):
        super().__init__()

        self.spectral = SpectralConv3D(
            width,
            width,
            *modes
        )

        self.local = nn.Conv3d(
            width,
            width,
            kernel_size=1
        )

        self.norm = nn.InstanceNorm3d(width)
        self.film = FiLM(cond_dim, width)

    def forward(self, x, cond):

        x1 = self.spectral(x)
        x2 = self.local(x)

        x = x1 + x2
        x = self.norm(x)

        x = self.film(x, cond)

        return F.gelu(x)

class FNO3D(BaseModel):

    def __init__(
        self,
        in_channels=8,
        out_channels=7,
        base_channels=32,
        modes=(16,16,16),
        depth=4,
        cond_dim=2         
    ):
        super().__init__()

        self.lift = nn.Conv3d(
            in_channels,
            base_channels,
            kernel_size=1
        )

        self.blocks = nn.ModuleList([
            FNOBlock3D(base_channels, modes, cond_dim)
            for _ in range(depth)
        ])

        self.proj = nn.Sequential(
            nn.Conv3d(base_channels, 128, 1),
            nn.GELU(),
            nn.Conv3d(128, out_channels, 1)
        )

    def forward(self, x, cond):
        x = self.lift(x)
        for block in self.blocks:
            x = block(x, cond)

        x = self.proj(x)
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