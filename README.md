# digiMixTank

This project introduces a machine learning framework for predicting three-dimensional flow fields in mechanically stirred mixing vessels directly from vessel geometry and operating conditions. Using a dataset of 2200 steady RANS ($k$–$\varepsilon$) simulations with the Multiple Reference Frame (MRF) approximation, across single- and multi-impeller configurations, baffled and unbaffled tanks, and column reactors, we benchmark three deep learning paradigms: 3D convolutional U-Nets, Neural Operators (FNO), and point cloud attention models (Transolver). Physical fidelity is evaluated through the impeller Power Number and Flow Number computed from the predicted fields; Transolver achieves average relative errors of 16% and 2.9% over 200 unseen configurations, and predicts a new design about 50 times faster than a RANS-MRF simulation. This repository provides the code to train and validate the models on the published dataset.

![](assets/digiMixTank.webp)



## Reference


**"digiMixTank: A Machine Learning Framework for Predicting 3D Flow Fields in Stirred Mixing Vessels"**  
Authors: Mahdi Naderibeni, Liang Wu, David M.J. Tax  
*Chemical Engineering Journal* (2026). [https://doi.org/10.1016/j.cej.2026.185774](https://doi.org/10.1016/j.cej.2026.185774)


## [Dataset](https://doi.org/10.4121/4c95cb00-91db-4c57-a16a-c11cd6d9adf1)

The dataset consists of 2200 steady-state single-phase flow simulations of mechanically stirred mixing tanks with Rushton turbine impellers, split into `train/` (2000 samples) and `eval/` (200 samples).

Each sample corresponds to a unique vessel configuration and operating condition defined by:
- Tank geometry (liquid height, number of baffles, baffle width, bottom shaft)
- Impeller geometry (number of impellers, clearances, disk and blade dimensions)
- Stirring rate and kinematic viscosity

Each sample includes:
- A voxel grid ($28 \times 28 \times 168$) with spatial coordinates $(x, y, z)$, signed distance fields to the impeller and walls, and a fluid mask
- Nondimensionalized pressure $(p)$, velocity $(u, v, w)$, turbulent viscosity $(\nu_t)$, turbulent kinetic energy $(k)$ and dissipation rate $(\varepsilon)$ on the grid
- The same input features and fields at the original mesh points: impeller surface, static walls and baffles, and internal cells


> Note: Full dataset is hosted separately (see link to [4TU.ResearchData](https://doi.org/10.4121/4c95cb00-91db-4c57-a16a-c11cd6d9adf1)). 



## Repository Structure

```
digiMixTank/
│
├── src/digiMixTank/ 		# Core library (datasets, losses, models, training loop)
├── notebooks/ 			# Loading and visualizing a dataset sample
├── configs/base.yaml 		# A typical model config_file
├── scripts/train.py 		# Main code for loading and training
├── scripts/make_configs.py 	# A tool for automating model config_file generation
├── assets/ 			# Figures
├── index.html 			# Project page
├── requirements.txt
└── README.md
```



## Installation

``` 
git clone https://github.com/mahdinaderib/digiMixTank.git
cd digiMixTank

python -m venv venv
source venv/bin/activate  

pip install -r requirements.txt
pip install .
```

---


## Usage


### 1. Explore examples
See the `notebooks/` directory for a walkthrough of one dataset sample.

### 2. Train a model
make sure you have the dataset folder (download from [4TU.ResearchData](https://doi.org/10.4121/4c95cb00-91db-4c57-a16a-c11cd6d9adf1)) extracted to `../digiMixTank-Data/train` and `../digiMixTank-Data/eval`, or set `data.train_dir` and `data.eval_dir` in the config.
```
python scripts/train.py ./configs/base.yaml
```
Choose the model with `model.type` (`UNet`, `FNO` or `Transolver`). The configurations used in the paper:

| Model      | `train.lr` | `train.batch_size` |
|------------|-----------:|-------------------:|
| UNet       | 5e-4       | 4                  |
| FNO        | 5e-4       | 1                  |
| Transolver | 1e-4       | 1                  |


### 3. Generate experiment configurations

```
python scripts/make_configs.py ./configs/base.yaml --train-dir ../digiMixTank-Data/train --eval-dir ../digiMixTank-Data/eval
```
This will generate multiple configuration files for parameter sweeps, plus a list of `sbatch` commands for a SLURM cluster. Add `--val-size 200` to hold out 200 training samples for validation, as in the hyperparameter search of the paper.



## License
MIT, see [LICENSE](LICENSE). `src/digiMixTank/models/transolver_base.py` is adapted from [thuml/Transolver](https://github.com/thuml/Transolver) (MIT).



## Citation
If you use this code or the dataset in your research, please cite the paper and/or the dataset:

```
@article{Naderibeni2026digimixtank,
  author  = {Naderibeni, Mahdi and Wu, Liang and Tax, David M. J.},
  title   = {{digiMixTank: A Machine Learning Framework for Predicting 3D Flow Fields in Stirred Mixing Vessels}},
  journal = {Chemical Engineering Journal},
  year    = {2026},
  pages   = {185774},
  doi     = {10.1016/j.cej.2026.185774}
}

@misc{Naderibeni2026data,
  author       = {Naderibeni, Mahdi and Wu, Liang and Tax, David M. J.},
  title        = {{Data underlying the publication: digiMixTank: A Machine Learning Framework for Predicting 3D Flow Fields in Stirred Mixing Vessels}},
  year         = {2026},
  publisher    = {4TU.ResearchData},
  doi          = {10.4121/4c95cb00-91db-4c57-a16a-c11cd6d9adf1}
}
```
