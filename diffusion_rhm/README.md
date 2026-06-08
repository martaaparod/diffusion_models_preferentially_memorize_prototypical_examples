# RHM Experiments

---

## Running experiments

An example of the script used is available at [run.sh](run.sh). The code (must be ran from the [diffusion_rhm](diffusion_rhm) directory) can be 
used to:
1. Train diffusion models and save checkpoints of the U-Net. At each evaluation step, sample a batch of generated data 
points and compute summary statistics, including:
   - Fraction of generated samples that are exact copies of the training set
   - Fraction of valid samples
   - Indices of training examples that appear in the generated batch
   - Number of tuples that satisfy each rule and layer in the RHM
   - Number of tuples that are memorized for each rule and layer in the RHM

Additionally, we record the rule-wise frequency of string tuples in the train set for each rule and layer in the RHM, 
as well as the log-probability of each training set element.

2. Sample data points from existing checkpoints in the results directory and store the statistics 
of the generated batch.

---

## Relevant Parameters

Every layer in the RHM is uniformly distributed excluding the corresponding `--zipf_layer`, where we instead sample 
rules according to Zipf's law. For every rule index $m^\prime \in \{1, \dotsc, m\}$,

$$
p(m^\prime) = \frac{(m^\prime)^{-\alpha}}{\sum_{k=1}^{m} k^{-\alpha}},
$$

where $\alpha$ denotes the Zipf exponent. The same distribution is applied to the rules of all symbols belonging to the 
target layer.

- `--num_layers`: the number of layers ($L$) in the RHM setup.
- `tuple_size`: the number of features ($s$) per branch.
- `--num_features`: the number of symbols ($v$) at each level.
- `--num_synonyms`: the number of rules per symbol ($m$) at each level.
- `--zipf_exponent`: Zipf law exponent $\alpha$ used to specify the distribution of the rules at the target layer.
- `--zipf_layer`: layer $\ell_z$ in the RHM at which the Zipf distribution is inserted (all other layers are uniformly 
distributed). The value must be an integer in the range $[0, L-1]$. At $\ell_z = 0$ Zipf is inserted at the root level 
of the hierarchy, at $\ell_z = L-1$ Zipf is inserted at the leaf level of the hierarchy.
- `--unique`: whether enforcing uniqueness of samples when introducing Zipf's law in one of the layers of the hierarchy.
- `--resume_checkpoint`: whether resuming training from the latest checkpoint that corresponds to a complete epoch.

---

## Analysis

An explanation of the computed statistics at each checkpoint and an example of how to produce the main plots from the paper
is available in [analysis.ipynb](analysis.ipynb).
