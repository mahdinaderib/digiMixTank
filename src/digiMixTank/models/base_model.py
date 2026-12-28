import os
import torch.nn as nn
import torch

class BaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.name = None
        self.dir = None

    def save(self, epoch=None, optimizer_state_dict=None, val_loss=None):
        if epoch or epoch==0:
            path = os.path.join(self.dir, f"model_{epoch}.pth")
        else:
            path = os.path.join(self.dir, f"model.pth")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.state_dict(),
                "optimizer_state_dict": optimizer_state_dict,
                "val_loss": val_loss,
            },
            path
        )
        print(f"Saved model in {path}")


    def load(self, model_pth, device):

        checkpoint = torch.load(
            model_pth,
            map_location=device,
            weights_only=False
        )

        self.load_state_dict(
            checkpoint["model_state_dict"]
        )

        print(
            f"Loaded model from epoch "
            f"{checkpoint['epoch']}"
        )

        print(
            f"Validation loss: "
            f"{checkpoint['val_loss']:.6f}"
        )    

    def count_parameters(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(self)
        print(f"--- Model Complexity ---")
        print(f"Total Parameters:     {total_params:,}")
        print(f"Trainable Parameters: {trainable_params:,}")
        
        # 3D U-Nets grow fast. Let's check the size in MB (assuming float32)
        param_size_mb = total_params * 4 / (1024**2)
        print(f"Model Size on Disk:   ~{param_size_mb:.2f} MB")
