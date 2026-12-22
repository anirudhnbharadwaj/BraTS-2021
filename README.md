# What attention gates add to brain tumor segmentation

A controlled comparison of a standard U-Net and an Attention U-Net on multimodal MRI from BraTS 2021. One
pipeline trains either model from the same configuration file, over the same data, augmentation, schedule and
logging, so the architecture is the only thing that changes.

[Project page](https://anirudhnbharadwaj.vercel.app/projects/brats-attention) · [Dataset: BraTS 2021 Task 1](https://www.kaggle.com/datasets/dschettler8845/brats-2021-task1)

<p align="center">
  <img src="docs/figures/prediction.webp" alt="Attention U-Net prediction beside the ground truth, with the four MRI modalities" width="760" />
</p>

## Results

Five-fold cross-validation, 52 epochs per fold, two H100 GPUs.

| Region | Dice, both models | HD95, U-Net | HD95, Attention U-Net |
|---|---:|---:|---:|
| Whole tumor | 0.88 | 12 mm | **10 mm** |
| Tumor core | 0.86 | 9 mm | **7 mm** |
| Enhancing tumor | 0.82 | 7.5 mm | **5.5 mm** |

- **Attention gates sharpen the boundary.** HD95 improves by about 2 mm on every region at equal Dice.
- Precision on tumor core rises from 0.87 to 0.89.
- Overlap and boundary distance are reported together, because each one sees something the other does not.

| U-Net training loss | Attention U-Net training loss |
|---|---|
| ![U-Net training loss across five folds](docs/figures/loss_unet.webp) | ![Attention U-Net training loss across five folds](docs/figures/loss_attention_unet.webp) |

## Data

FLAIR, T1, T1ce and T2 are stacked into one tensor and resized to 128 × 128 × 144. About 98% of the voxels are
background, so training uses DiceFocalLoss with inverse-frequency class weights.

<p align="center">
  <img src="docs/figures/modalities.webp" alt="A preprocessed BraTS 2021 scan: four modalities and the labeled ground truth mask" width="860" />
</p>

## Running it

```bash
git clone https://github.com/anirudhnbharadwaj/BraTS-2021.git
cd BraTS-2021
python -m venv brain_seg_env && source brain_seg_env/bin/activate
pip install -r requirements.txt
```

Place the dataset in `Dataset/BraTS2021_Training_Data`, then train one model or both:

```bash
python main.py --config config/hyperparams.json --model AttUNet   # or StdUNet, or both
```

On a SLURM cluster, submit `run_braTS_WB.slurm`. Runs are logged to Weights & Biases when `WANDB_API_KEY` is
set. Logs, plots, predictions and checkpoints are written to `outputs_<model>/`. The code was developed with
Python 3.11.4 and CUDA 11.8.

| Path | Contents |
|---|---|
| `models/UNet/models.py` | Standard and Attention U-Net |
| `data/` | Loading, preprocessing and augmentation |
| `main.py` | Training, cross-validation and evaluation |
| `config/hyperparams.json` | All hyperparameters, tuned with Optuna |

Joint course project for CAP 5610 Machine Learning, University of Central Florida, 2025. I built the pipeline,
the Attention U-Net and the visualizations. My project partner built the preprocessing, the standard U-Net and
the metrics.
