
# A Deep Dive into MMD-GAN

**Theoretical analysis, experimental reproduction and exploration of regularization strategies for Maximum Mean Discrepancy Generative Adversarial Networks.**

Academic project — MVA Master's, Generative Models, 2025–2026.

**Authors:** Itaï Zehavi and Jules Royer.

[Project report (PDF)](report/report.pdf) · [Original paper](https://arxiv.org/abs/1801.01401) · [Original implementation](https://github.com/mbinkowski/MMD-GAN)

---

## 1. Project Overview

Maximum Mean Discrepancy Generative Adversarial Networks (MMD-GANs)
provide an alternative to Wasserstein GANs by relying on kernel-based
discrepancies between probability distributions.

This project investigates the mathematical foundations and practical
behavior of MMD-GANs, building upon the paper *Demystifying MMD GANs*
(Bińkowski et al., ICLR 2018).

Our investigation revolves around three scientific questions:

- How are Wasserstein GANs and MMD-GANs related through the framework
  of Integral Probability Metrics (IPMs)?
- How does finite-sample critic optimization affect the estimation
  of discrepancies and generator gradients?
- How do kernel geometry and critic feature representations influence
  generator optimization, and how can additional regularization
  improve training?

We combine mathematical analysis, controlled numerical experiments,
image generation benchmarks and exploratory regularization methods.


## 2. Scientific Contributions

- **Mathematical foundations:** study of WGANs and MMD-GANs
  through the unified framework of Integral Probability Metrics,
  with particular attention to MMD estimators and generator gradients.

- **Statistical analysis:** controlled numerical experiments
  investigating finite-sample critic-selection bias and the
  limitations of independent evaluation.

- **Experimental reproduction:** PyTorch implementation and
  benchmarking of MMD-GANs and WGAN-GP on two-moons and CIFAR-10,
  investigating kernel choice, critic capacity and regularization.

- **Research extensions:** analysis of kernel gradient geometry
  and exploration of two additional regularization mechanisms:
  a critic range penalty and a generator diversity penalty.

<p align="center">
  <img src="report/fig/samples_cifar_WGAN_reproduction.png" width="45%">
  <img src="report/fig/samples_cifar_MMDGAN_reproduction.png" width="45%">
</p>

*Generated CIFAR-10 samples from our WGAN-GP (left) and
MMD-GAN (right) implementations.*

The mathematical developments, experimental protocols and
detailed analysis are available in the
[scientific report](report/report.pdf).


## 3. Main Findings

- For a fixed critic, stochastic MMD gradients can be unbiased
  under appropriate mathematical assumptions. However, optimizing
  the critic on finite samples introduces an additional source of bias.
- Independent evaluation does not eliminate the bias associated
  with finite-sample critic selection. Our numerical experiments
  illustrate how this bias decreases as the critic-selection
  sample size increases.
- Kernel geometry and the scale of critic representations play
  an important role in the magnitude and usefulness of generator
  gradients.
- In our CIFAR-10 reproduction, WGAN-GP achieved better FID and
  KID scores than our baseline MMD-GAN implementation.
- The proposed regularization strategies showed encouraging
  improvements during training, but did not establish a robust
  overall improvement over the baseline.

The experimental conclusions should be interpreted in light of
our computational budget and limited multi-seed validation of
the CIFAR-10 experiments.

## 4. Repository Structure

| Path | Description |
| --- | --- |
| `report/` | Final scientific report, LaTeX source and figures |
| `mmd_gan_experiments/` | Modular PyTorch implementation of kernels, MMD estimators, models, metrics and utilities |
| `scripts/run_toy_moons.py` | Kernel and gradient penalty comparisons on the two-moons dataset |
| `scripts/run_bias_illustration.py` | Neural critic-selection and gradient bias experiments |
| `scripts/run_theorem2_data_split_demo.py` | Finite critic dictionary and data-splitting experiments |
| `scripts/run_cifar10.py` | MMD-GAN and WGAN-GP benchmarking on CIFAR-10 |
| `MMD_GAN_kernel_cifar.ipynb` | Interactive research notebook, including kernel analysis and proposed regularization methods |
| `run_experiments_colab.ipynb` | Experiment orchestration on Google Colab |
| `docs/experiments.md` | Detailed experimental protocols and execution instructions |
| `requirements.txt` | Python dependencies |

## 5. Installation

Clone the repository and create a Python virtual environment:

```bash
git clone https://github.com/julesroyer18/MMD-GANs.git
cd MMD-GANs

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

The implementation relies primarily on PyTorch, NumPy,
Matplotlib, scikit-learn and torchvision.

A CUDA-enabled GPU is recommended for the CIFAR-10 experiments.

## 6. Running the Experiments

The repository provides configurable command-line scripts for
the main experimental protocols.

The following commands are intended to provide lightweight
smoke tests rather than reproduce the final reported results.

### Two-moons kernel comparison

```bash
python -m scripts.run_toy_moons \
    --mode suite \
    --steps 2000 \
    --seeds 0
```

### Neural critic-selection bias

```bash
python -m scripts.run_bias_illustration \
    --num-seeds 3 \
    --critic-steps 200 \
    --train-size 128 \
    --holdout-size 128
```

### Theorem 2 data-splitting experiment

```bash
python -m scripts.run_theorem2_data_split_demo \
    --train-sizes 16,32,64 \
    --test-size 512 \
    --repetitions 50 \
    --truth-samples 10000
```

### CIFAR-10 benchmark

```bash
python -m scripts.run_cifar10 \
    --suite course \
    --steps 500 \
    --metrics-every 0 \
    --sample-every 250 \
    --save-every 250
```

For the full experimental configurations, hyperparameters,
expected outputs and additional execution options, see the
[experimental documentation](docs/experiments.md).

### Interactive experiments and research extensions

The notebook
[`MMD_GAN_kernel_cifar.ipynb`](MMD_GAN_kernel_cifar.ipynb)
contains additional exploratory experiments, kernel gradient
analysis and the implementation of the proposed critic range
and generator diversity penalties.

### Experimental outputs

Depending on the experimental protocol, the scripts automatically
generate:

- Training and validation curves.
- Generated samples and witness function visualizations.
- Model checkpoints.
- FID and KID evaluations.
- Machine-readable JSON summaries.
- Aggregated statistics across random seeds.

Generated outputs are stored in timestamped directories under
`results/`.

## 7. Scientific Report

The complete report contains the mathematical developments,
experimental protocols, results, interpretations and limitations
of this work.

- [Read the final report (PDF)](report/report.pdf)
- [View the LaTeX source](report/report.tex)
- [Browse the report figures](report/fig/)

To compile the report locally with a LaTeX installation:

```bash
cd report
latexmk -pdf report.tex
```

## 8. References

### Main reference

M. Bińkowski, D. J. Sutherland, M. Arbel and A. Gretton.
**Demystifying MMD GANs.**
International Conference on Learning Representations (ICLR), 2018.

- [Paper](https://arxiv.org/abs/1801.01401)
- [Original authors' implementation](https://github.com/mbinkowski/MMD-GAN)

Additional references are provided in the scientific report.

## 9. Authors

This project was conducted as part of the Generative Models
course of the MVA Master's program, 2025–2026.

- Itaï Zehavi
- [Jules Royer](https://github.com/julesroyer18)
