# Image Classification

A reproducible PyTorch project for classifying images from any domain using a
folder-per-class dataset. It includes data preparation, training, testing,
hyperparameter tuning, architecture search, experiment logging, and evaluation
reports.

## Dataset

Download the **Brain Tumor MRI Dataset** from [Kaggle](https://www.kaggle.com/datasets/vencerlanz09/bottle-synthetic-images-dataset).

## Dataset layout

Put each class in its own folder under `Images/`:

```text
Images/
  class_a/
    image_001.jpg
  class_b/
    image_002.jpg
```

The class folder names become the labels. The included `Images/` directory
contains five classes of bottle images, but the training code does not depend
on those names or on a fixed number of classes.

## Environment setup

Create an environment and install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For the recorded dependency snapshot:

```bash
python -m pip install -r requirements-lock.txt
```

## Prepare the data

Run all cells in `data_processing/data_analysis.ipynb`. It reads `Images/`,
preserves RGB color, applies EXIF orientation, resizes without changing the
image aspect ratio, and creates a deterministic, stratified image-level split:

- 70% training
- 15% testing
- 15% validation

Per-class counts are rounded as needed for datasets whose class sizes do not
divide evenly. The generated `processed_images/` directory contains:

```text
processed_images/
  train/<class_name>/
  test/<class_name>/
  validation/<class_name>/
  manifest.csv
  normalization.json
```

`manifest.csv` records the source image, class, and assigned split.
`normalization.json` stores RGB statistics calculated from the training split,
the split seed, and the image size. The loader checks that all three splits
have the same class folders. Splitting is by image; if images are correlated
by subject, object, scene, or source, use a group-aware split to avoid leakage.

## Train

The generic training configuration is `train_config.json`:

```bash
python train.py
```

Or select another supported architecture/configuration:

```bash
python train.py -c train_config.json --arch ResNet34 --lr 0.0003 --bs 16
```

The number of output classes is inferred from the training folders and saved
into the run's `train_config.json`. The `ImageClassificationDataLoader`
provides the same train, validation, and test folder interface for any class
names.

Training defaults to seed `42`, seeds Python, NumPy, PyTorch, data-loader
workers, and weighted sampling, and requests deterministic PyTorch operations.
Override the seed with `--seed`. Unsupported nondeterministic operations raise
an error. Exact reproduction still requires the same source files, generated
manifest and normalization values, configuration, pretrained weights, software
versions, and hardware.

Each training run records the raw tensor size of the best model and the exact
size of its `model_best.pth` checkpoint. It also records peak process RAM and,
when using an accelerator, peak device memory: CUDA allocated/reserved memory
or MPS allocated/driver memory. These values are included in the run's
`metrics.json` and the `training_summary` row of `training_log.csv`; epoch rows
also include the memory high-water marks observed up to that epoch. RAM is the
highest process RSS sampled after each batch in that run. MPS memory is sampled
after each batch, while CUDA reports PyTorch allocator high-water marks.

`training_log.csv` records the loss function and per-epoch training and
validation loss, accuracy, and seconds. Each test run appends test loss,
accuracy, overall accuracy, macro/weighted precision, recall and F1, and
macro ROC-AUC. `test_seconds` covers test-batch iteration (including lazy image
loading); `test_elapsed_seconds` also includes metric calculation.
`inference_seconds` and `model_forward_pass_time_seconds` report total
model-only forward-pass time, while `inference_time_seconds` includes input
transfer and forward passes. `mean_forward_pass_time_ms_per_image` is the
average model-only forward-pass duration per evaluated image. Existing CSV
headers are upgraded when the next row is written, retaining previous rows.

Supported architectures include ResNet18/34/50/101/152, SqueezeNet, and
EfficientNet-B0. Training writes checkpoints and run configuration under
`saved/training/`.

## Hyperparameter tuning and architecture search

Tune training hyperparameters with Optuna:

```bash
python tune.py -c train_config.json --trials 20 --epochs 5
```

Compare supported architectures and training settings:

```bash
python automl.py -c train_config.json --trials 20 --epochs 10
```

AutoML also searches five training augmentation policies: `none`, mild
`geometric`, mild `photometric`, `combined`, and torchvision `randaugment`.
It writes the selected policy into `best_config.json`, so training that config
uses the chosen augmentation. Policies are applied on the fly to training
samples only; validation and test images are not augmented, and source files
are not modified. AutoML selects by validation accuracy for the configured
trial budget; there is no universally best policy. Geometric flips/rotations
and color changes can change labels for some tasks; review the policy list in
`data_processing/data_loaders.py` for your domain before relying on a trial.

Both workflows use the validation split for model selection. Keep the test
split reserved for final evaluation.

## Test

Evaluate a trained checkpoint using the test split:

```bash
python test.py -c test_config.json \
  -m "saved/training/<experiment>/<timestamp>/model_best.pth"
```

The model's output class count is inferred from the prepared dataset, and must
match the checkpoint that is being evaluated. Testing results are written
under `saved/testing/` and appended to `training_log.csv`.

## Reproducibility notes

- Keep the generated `manifest.csv`, `normalization.json`, and run
  configuration with each checkpoint.
- Use `requirements-lock.txt` to recreate the recorded dependency set.
- The source and processed datasets, checkpoints, and `saved/` runs are not
  committed by default.
- For grouped or time-dependent data, update the splitting method so related
  samples cannot cross between train, validation, and test.
