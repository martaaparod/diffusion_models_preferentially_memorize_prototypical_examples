# CelebA experiments

---
## Setup

To train a diffusion model, you will need to download the CelebA dataset 
from [here](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html). Ensure there is a folder 
containing all .jpg files in [diffusion_celeba](.). The path to this directory
can be specified using `--data_dir`.

To evaluate the log-likelihood of generated samples, we use a fine-tuned ConvNeXt V2 nano model.
The checkpoint used is available 
[here](https://www.dropbox.com/scl/fi/bvfj4ziu4r9oepef4wbw5/checkpoint_epoch_0006.pt?rlkey=a14hfci8j991bzffxqdaira6c&st=vqrh8ax0&dl=0), 
and should be placed in [evals](evals).

---

## Running experiments

The code (must be run from the [diffusion_celeba](.) directory) can be 
used to:
1. Train diffusion models, save checkpoints of the U-Net, sample images and store the statistics of 
the generated batch:
    - FID score
    - Fraction of memorized images
    - Train indices of each memorized image
    - Log-likelihood of each generated image

```python
python main.py --task train --epochs 100000 --batch_size 512 --lr 1e-5 --train_size 10000
```
2. Sample images from existing checkpoints in the results directory and store the statistics 
of the generated batch.

```python
python main.py --task eval --train_size 10000
```

The number of sampled images per checkpoint can be adjusted using `--sample_batch_size` 
and `--sample_n_batches`, where the total number of images sampled will be `sample_batch_size`*`sample_n_batches`.

---

## Files for evaluating results

- [ising_params.npz](evals/ising_params.npz): contains the $h$ and $J$ parameters of the Ising model, estimated for the 
CelebA dataset and the attributes analyzed (indices 21 and 37 of CelebA attributes are excluded),

$$
\log (p(\mathbf{x})) \sim \sum_i \sigma_i \left (h_i + \sum_j J_{ij} \right).
$$

- [list_attr_celeba.txt](evals/list_attr_celeba.txt): contains the attribute labels of the CelebA dataset (downloaded from 
[here](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)).
- [stats_celeba_64.npz](evals/stats_celeba_64.npz): contains the precomputed statistics of 50,000 CelebA test images 
(resized to $64 \times 64$) used to compute the Frechet Inception Distance (FID) of generated samples. Statistics were 
computed using the `pytorch_fid` package with the default Inception-v3 features (2048-dimensional embeddings).

---

## Analysis

An example of the code used to produce the plots from the paper is available at [analysis.ipynb](analysis.ipynb). 
