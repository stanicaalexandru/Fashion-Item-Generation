# Fashion Item Generation: DCGAN vs. Diffusion on Fashion-MNIST

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stanicaalexandru/fashion-item-generation/blob/main/fashion_item_generation.ipynb)

Deep Learning course project (6.3), Stănică Alexandru-Nicușor.

The project trains two families of generative models on Fashion-MNIST, a DCGAN in three configurations and a small
denoising diffusion model (DDPM). It compares their image quality, diversity and speed, studies mode collapse, and
reuses both models for image inpainting.

![Samples from each model](results/figures/fig09_samples.png)

## Main results

Measured on 5,000 generated images per run, on a Tesla T4.

| Model | Training (min) | Sampling (s / 1,000 images) | FID-F ↓ | Precision ↑ | Recall ↑ |
|---|---|---|---|---|---|
| Real training images | - | - | 1.55 | 0.865 | 0.845 |
| DCGAN-tutorial | 13.6 | 0.067 | 355.06 | 0.746 | 0.054 |
| DCGAN-tuned | 13.7 | 0.065 | 46.18 | 0.707 | 0.603 |
| DCGAN-unstable | 13.6 | 0.064 | 347.87 | 0.720 | 0.004 |
| Diffusion, DDIM 50 steps | 50.4 | 21.3 | 18.78 | 0.834 | 0.764 |
| Diffusion, DDIM 100 steps | 50.4 | 42.6 | **14.45** | 0.831 | **0.784** |

- **Quality:** the diffusion model gives the best images and the highest diversity.
- **Speed:** the GAN generates images hundreds of times faster.
- **Equal training time (about 13 minutes):** the two are nearly tied on FID-F.
- **Mode collapse:** the loss curves alone do not reveal it. Recall and class coverage do.
- **Inpainting:** the diffusion model (RePaint) has the lowest pixel errors on all three masks.

FID-F uses features from a classifier trained on Fashion-MNIST, so its values are **not comparable** with FID values
from other papers. The full tables are in [`results/tables`](results/tables).

The committed notebook shows a second run that reloaded the trained models. Its quality scores are identical to those in
`results/`, and only the measured sampling times differ slightly. The training history of the first run is in
[`training_curves.csv`](results/tables/training_curves.csv).

![Inpainting results](results/figures/fig11_inpainting.png)

## How to reproduce the results

### Google Colab (recommended)

1. Click the **Open in Colab** badge above.
2. Select **Runtime → Change runtime type → GPU**.
3. In the configuration cell, set `MODE = "smoke"` and select **Runtime → Run all**. This only checks that every cell runs. Its numbers have no meaning.
4. Set `MODE = "full"` and select **Runtime → Run all** again. On a Tesla T4, training all models takes about 1.5 hours, and the evaluation takes about one more hour.
5. Download `outputs_full.zip`, which contains all tables, figures, models and hyperparameters.

Optional: set `USE_DRIVE = True` to store the trained models in Google Drive, so that finished models survive a disconnect.

### Local machine

A CUDA GPU is strongly recommended.

```bash
git clone https://github.com/stanicaalexandru/fashion-item-generation.git
cd fashion-item-generation
pip install -r requirements.txt
jupyter notebook fashion_item_generation.ipynb
```

The dataset is downloaded automatically. The seed is fixed (42), but some GPU operations are not deterministic, so a new run may give slightly different numbers.

## Repository contents

| Path | Contents |
|---|---|
| `fashion_item_generation.ipynb` | The complete experiment |
| `results/figures/` | The 12 figures of the report |
| `results/tables/` | Result tables and training curves (CSV) |
| `results/config.json` | All hyperparameters and the hardware used |
| `scripts/plot_fig08.py` | Redraws figure 8 from the saved results, with non-overlapping labels |
| `requirements.txt` | Python packages |

## Sources

- Starting code: [TensorFlow DCGAN tutorial](https://www.tensorflow.org/tutorials/generative/dcgan), rewritten in PyTorch and adapted.
- Dataset: [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Xiao, Rasul and Vollgraf, 2017).
- Methods: DCGAN (Radford et al., 2016), DDPM (Ho et al., 2020), DDIM (Song et al., 2021), RePaint (Lugmayr et al., 2022), latent-search inpainting (Yeh et al., 2017).

The full list of references is at the end of the notebook.
