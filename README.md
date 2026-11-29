# Universal Sticker Attacks and Adversarial Training on Traffic Signs

Research project by **Aditya Kumar** (supervisor: **Dinesh Pandey**), Galgotias University.

T

## Main finding (our run, GTSRB, test set of 12,700 images)

| Model | Clean | FGSM (eps 0.22) | PGD (30 steps) | Black sticker | White sticker | Black + white |
|---|---|---|---|---|---|---|
| Standard | 92.07 | 18.57 | 5.94 | 7.41 | 8.30 | 2.80 |
| FGSM adversarial training | 90.20 | 50.94 | 12.49 | 7.76 | 8.59 | 1.82 |
| PGD adversarial training | 90.47 | 49.67 | 32.56 | 8.47 | 6.32 | 4.20 |

One 12x12 sticker (14.1% of a 32x32 sign), found by a black-box search that takes seconds and applied unchanged to every sign,
lowers all three networks to 6-9% accuracy. Adversarial training against L-infinity noise did not protect against it.

## What is new in this repository

- `stickers.py` - universal black/white sticker attack (black-box, output probabilities only), with two safeguards for
  multi-sticker search: `allow_overlap=False` and `require_improvement=True`.
- `app.py` - Streamlit dashboard (attack studio, defense comparison, sticker studio, reports, live log).
- Experiment 5 in `experiments.py` - attacks the trained models with stickers.
- `attacks.py` additionally contains a momentum FGSM attack.

## How to run

1. `pip install -r requirements.txt` (plus `streamlit` and `plotly` for the dashboard).
2. Data: `data/GTSRB/trainingset` + `training.csv`, `data/GTSRB/testset` + `test.csv`; MNIST is in `datasets/mnist_data`.
3. Train and attack (GTSRB): `python experiments.py --dataset-name traffic_signs`
   (set `run_experiment_1`, `run_experiment_2`, `run_experiment_sticker` at the top of `experiments.py`).
   For MNIST: `python experiments.py --dataset-name MNIST`.
4. Results and logs are written to `results_folder/<dataset>/log.txt`; checkpoints to `checkpoints/`.
5. Dashboard: `streamlit run app.py`.

Hyperparameters and sticker settings are in `configs.py`. Both GPU and CPU are supported (GPU recommended).
Training the three GTSRB models and running the sticker attack took about 51 minutes on one CUDA GPU.

## Files

- `experiments.py` - main file; experiments 1-5.
- `attacks.py` - FGSM, PGD, momentum FGSM.
- `stickers.py` - universal sticker attack.
- `models.py`, `datasets.py`, `trainer.py`, `helper.py`, `logger.py`, `configs.py` - networks, data, training, utilities, logging, configuration.
- `app.py` - dashboard.
- `an_example_of_execution_results/` - example output of the original implementation (executed in 2020).

## Citation

Kumar A and Pandey D (2026) Fooled by a sticker: PGD adversarial training and universal sticker attacks for traffic sign recognition.
