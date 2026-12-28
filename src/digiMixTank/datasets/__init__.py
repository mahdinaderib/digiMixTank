
from .points import PointsDataset
from .voxels import VoxelDataset

DATASET_REGISTRY = {
    "PointsDataset": PointsDataset,
	"VoxelDataset": VoxelDataset,
    }