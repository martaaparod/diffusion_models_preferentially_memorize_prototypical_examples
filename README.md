# Diffusion Models Preferentially Memorize Prototypical Examples or: Why Does My Diffusion Model Love Slop?

This repository contains the code to run the experiments from the paper available at [https://arxiv.org/pdf/2605.30642](https://arxiv.org/pdf/2605.30642). 
The repository contains code to train a diffusion model and run experiments in 
the RHM and CelebA.

---
## Random Hierarchy Model (RHM)
The code provided is used to train discrete diffusion models on strings generated according to the RHM. It is derived 
from the implementation used in *How Compositional Generalization and Creativity Improve as Diffusion Models are 
Trained* (Favero et al., 2025) available at [https://github.com/AntonioScl/minimal_diffusion_rhm](https://github.com/AntonioScl/minimal_diffusion_rhm).

Contains:
- Code for building the RHM variants with Zipf distribution and uniqueness of samples
- Code for training Discrete Diffusion models
- Code for evaluations of memorized and valid samples and subtuples
- Code to compute the log-likelihood of training and generated data

---
## CelebA
The code provided is used to train DDPMs on subsets of CelebA.

Contains:
- Code for training models
- Architectures used for the U-Net
- Code for evaluations of generalization (FID), memorization and log-likelihood estimation of sampled images
- Code used to create plots

---
## Citation
```angular2html
@inproceedings{diffusionmodelspreferentiallymemorize,
title={Diffusion Models Preferentially Memorize Prototypical Examples or: Why Does My Diffusion Model Love Slop?},
author={Marta Aparicio Rodriguez, Anastasia Borovykh, Grigorios A. Pavliotis, Daniel J. Korchinski},
booktitle={Forty-third International Conference on Machine Learning},
year={2026},
url={https://openreview.net/forum?id=ZIFQJumCbK}
}
```
