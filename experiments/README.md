# Experiments

Non-production research, training, evaluation, and datasets.  
**Nothing here is imported by the production API.**

## Structure

```
experiments/
├── data/           # Training datasets (synthetic, fusion, trajectory)
├── training/
│   ├── fusion/     # FusionMLP training + dataset generation scripts
│   ├── trajectory/ # Trajectory transformer training
│   └── anomaly/    # Isolation Forest training
├── evaluation/
│   ├── fusion/     # Adversarial, OOD, and external validation evals
│   └── trajectory/ # Trajectory model evaluation
└── results/        # Saved evaluation outputs, plots, training histories
```

## Running training scripts

All scripts must be run from the **project root** (`aisecops/`):

```bash
cd aisecops/
python experiments/training/fusion/train_fusion.py
python experiments/training/trajectory/train.py
python experiments/training/anomaly/train.py
```

## Updating production models

After retraining, copy the new checkpoint to `models/`:

```bash
cp experiments/results/fusion_model_new.pt models/fusion_model.pt
```
