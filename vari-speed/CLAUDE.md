# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Variable-speed bearing fault diagnosis research project using the **University of Ottawa (UOttawa) vibration dataset**. The goal is few-shot, cross-condition (cross-speed) fault classification on CWT time-frequency images, built around a custom **PI-Net (Physics-Informed Network)** architecture.

## Dataset

- **Raw data**: `raw_data/` contains 60 `.mat` files from the UOttawa dataset
- File naming: `{FaultCode}-{Condition}-{Trial}.mat` (e.g., `I-A-1.mat` = Inner Race fault, condition A, trial 1)
- Fault codes: H=Healthy, I=Inner_Race, O=Outer_Race, B=Ball, C=Combined (5 classes)
- Conditions A/B/C/D represent different operating speeds
- Each file contains `Channel_1` (vibration signal) at 200kHz sampling rate
- **Processed images**: Generated into `dataset_image/` by `data_preprocess.py`, organized as ImageFolder (`dataset_image/{ClassName}/`)

## Pipeline

1. **Preprocessing** (`data_preprocess.py`): Reads raw `.mat` signals, applies CWT (continuous wavelet transform, `cgau8` wavelet, 64 scales), saves time-frequency heatmap images via sliding window (4000 points, 50% overlap)
2. **Training/Evaluation**: Multiple experiment scripts train models on source condition(s) and evaluate on target condition(s) in a 4x4 cross-condition matrix

## Key Commands

```bash
# Step 1: Generate CWT images from raw .mat files (creates dataset_image/)
python data_preprocess.py

# Step 2: Run the full 4x4 cross-condition PI-Net experiment
python run_final_full.py

# Baseline CNN (ResNet-18) full matrix experiment
python run_few.py

# Multi-model comparison (PINet vs ResNet vs DANN)
python multi_compare.py
```

## Architecture: PI-Net (PhysicsInformedResNet)

The core model is a ResNet-18 backbone enhanced with two custom modules, defined across several files (canonical version in `run_final_full.py`):

- **ASC_Block** (Adaptive Scale Convolution): Multi-branch dilated convolutions (dilation 1/2/3) with residual connection after layer3. Handles variable-speed ridge spacing in CWT images.
- **ID_TFA** (Impulse-Driven Time-Frequency Attention): Zero-parameter attention after layer4. Combines frequency-resonance awareness (temporal variance) with spatial energy awareness (SimAM-style).

Forward path: `ResNet layers 1-2 -> layer3 -> ASC -> layer4 -> ID_TFA -> avgpool -> fc(512 -> 5)`

## Experiment Scripts

| Script | Purpose |
|---|---|
| `run_final_full.py` | PI-Net + LabelSmoothing, 4x4 matrix, 50-shot. **Primary experiment.** |
| `run_few.py` | Baseline ResNet-18, 4x4 matrix, 50-shot |
| `run_physical.py` | Ablation: Base vs ASC vs ID_TFA vs ASC+ID_TFA |
| `attn_ablation.py` | Attention module comparison (CoordAtt, SimAM, CBAM, ECA, ASPP, DropBlock) |
| `loss_ablation.py` / `PInet_loss.py` | Loss function ablation (CE, LabelSmoothing, Focal, etc.) |
| `compare_modal.py` | Modality ablation: 1D CNN vs 2D STFT vs 2D CWT |
| `multi_compare.py` | Multi-model comparison with DANN baseline, supports checkpointing |
| `tsne.py` / `tsne_all.py` | t-SNE feature visualization from saved model weights |
| `plot.py` / `plot_macro_curve.py` | Signal and CWT visualization plots |

## Training Conventions

- Few-shot setting: `SAMPLES_PER_CLASS = 50` with `random.seed(42)` for reproducible subsampling
- Cross-condition split: source condition -> train, target condition -> test (all trials)
- Same-condition split: trials 1,2 -> train, trial 3 -> test
- Images resized to 224x224 with ImageNet normalization
- Optimizer: Adam, LR=0.0001, CosineAnnealingLR scheduler (in `run_final_full.py`)
- Model weights saved for A->D task as `best_pinet_A2D.pth`

## Dependencies

PyTorch, torchvision, torchaudio, scipy, pywt (PyWavelets), numpy, pandas, matplotlib, seaborn, scikit-learn, tqdm

## Notes

- PI-Net module definitions (ASC_Block, ID_TFA, PhysicsInformedResNet) are duplicated across files. The canonical version with label smoothing is in `run_final_full.py`.
- Chinese (SimHei font) is used for matplotlib labels in many scripts. `plt.rcParams['font.sans-serif'] = ['SimHei']` is set globally.
- Results are saved as CSV files and confusion matrix PNGs in the project root.
