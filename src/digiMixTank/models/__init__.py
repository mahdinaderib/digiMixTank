from .unet import UNet3D
from .fno import FNO3D
from .transolver import Transolver
from .training import train_function

MODEL_REGISTRY = {
    "UNet": {
        "model": UNet3D,
        "trainer": train_function,
    },
    "FNO": {
        "model": FNO3D,
        "trainer": train_function,
    },
    "Transolver": {
        "model": Transolver,
        "trainer": train_function,
    },
}