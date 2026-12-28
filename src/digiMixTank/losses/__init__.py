
from .points import PointsLoss
from .voxels import VoxelsLoss
LOSS_REGISTRY = {
    "PointsLoss": PointsLoss,
    "VoxelsLoss": VoxelsLoss,
    }