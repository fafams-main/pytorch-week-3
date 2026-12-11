# Oxford-IIIT Pet Classification Using PyTorch


## 1. Project Overview

This project focuses on building an image classification system using the **Oxford-IIIT Pet Dataset** and PyTorch.

The goal is to develop models that can identify the correct breed of a cat or dog from an input image. The dataset contains 37 different pet categories, making this a multi-class image classification problem.

The project compares different approaches to image classification:

- A trivial baseline that predicts the majority class.
- A custom Convolutional Neural Network (CNN) trained from scratch.
- A pretrained ResNet18 with a frozen backbone.
- A pretrained ResNet18 with partial fine-tuning.

The main objective is to investigate whether transfer learning provides better classification performance than a CNN trained from scratch, while also considering model complexity, training time, and inference cost.

**Main objective:** Build, train, and evaluate multiple image classification models using a consistent dataset split and determine which approach provides the best balance between performance and computational cost.

---

# Part A: Results

## 2. Final Model Comparison

### Model comparison (validation split, 736 images)

These values come from the training scripts (`train_eval.py`, `ResNet_eval.py`, `resnet_fine_tune_eval.py`), which evaluate on the **validation** split at the end of training. Macro averages.

| Model | Seed | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Trivial Baseline | n/a | 0.0272 | 0.0007 | 0.0270 | 0.0014 |
| CNN from Scratch | 67 | 0.3492 | 0.3701 | 0.3494 | 0.3194 |
| CNN from Scratch | 120 | 0.2962 | 0.3708 | 0.2968 | 0.2857 |
| ResNet18 Frozen | 67 | 0.8967 | 0.8969 | 0.9024 | 0.8958 |
| ResNet18 Frozen | 120 | 0.8899 | 0.9034 | 0.8895 | 0.8891 |
| ResNet18 Frozen | 42 | 0.9049 | 0.9137 | 0.9051 | 0.9052 |
| ResNet18 Fine-Tuned | 42 | 0.9049 | 0.9137 | 0.9051 | 0.9052 |
| ResNet18 Fine-Tuned | 67 | 0.9076 | 0.9127 | 0.9073 | 0.9074 |
| ResNet18 Fine-Tuned | 120 | 0.9076 | 0.9112 | 0.9075 | 0.9069 |

The trivial baseline predicts one class for every image, so 36 of 37 classes score zero precision and the macro precision is about 0.0007.

### Model comparison (official test set, 3,669 images)

*All final results should be calculated on this held-out test set.*

**CustomCNN**

- Validation samples: 736
- Test Images processed: 3669
- Test Images Correctly Classified: 1158
- Train Test Classifier Test Accuracy: 0.3156
- Train Test Classifier Test Recall: 0.3157
- Train Test Classifier Test Precision: 0.3485
- Train Test Classifier Test F1: 0.2962
- (venv)

**Frozen-Resnet**

- Test Images processed: 3669
- Test Images Correctly Classified: 3163
- Train Test Classifier Test Accuracy: 0.8621
- Train Test Classifier Test Recall: 0.8621
- Train Test Classifier Test Precision: 0.8728
- Train Test Classifier Test F1: 0.8604

**Fine-tuned-ResNet**

- Test Images processed: 3669
- Test Images Correctly Classified: 3243
- Train Test Classifier Test Accuracy: 0.8839
- Train Test Classifier Test Recall: 0.8836
- Train Test Classifier Test Precision: 0.8891
- Train Test Classifier Test F1: 0.8814

Your draft also lists 0.8891 and 0.8814 next to "Recommended model" and "Reason". These look like precision and recall pasted into the wrong fields. The CI check compares against a test precision of 0.8885 (tolerance 0.002).

### Model cost comparison

Training times are wall-clock on the local CPU (AMD Ryzen 7 5700X).

| Model | Trainable Parameters | Training Time | Checkpoint Size |
|---|---:|---:|---:|
| CNN from Scratch | about 1,026,181 | 127.6 min (seed 67), 132.8 min (seed 120), 50 epochs each | 21.2 MB |
| ResNet18 Frozen | 18,981 | 34.4 min (seed 120, 40 epochs) | 42.7 MB |
| ResNet18 Fine-Tuned | 8,412,709 | 64.0 min (seed 67, 60 epochs), 55.2 min (seed 120, early stop at epoch 50) | 74.8 MB |

Average time per epoch: CNN about 153-159 s, frozen ResNet about 52 s, fine-tuned ResNet about 64-66 s.

### Multi-seed comparison

To investigate how consistently the models perform, the experiments use at least three random seeds. The table shows **validation accuracy**.

| Model | Seed 42 | Seed 67 | Seed 120 | Mean Accuracy |
|---|---:|---:|---:|---:|
| CNN from Scratch | `[Not Accomplished yet]` | 0.3492 | 0.2962 | 0.3227 (2 seeds) |
| ResNet18 Frozen | 0.9049 | 0.8967 | 0.8899 | 0.8972 |
| ResNet18 Fine-Tuned | 0.9049 | 0.9076 | 0.9076 | 0.9067 |

The train/validation split always uses `random_state=67` in `data.py`, so every seed uses the same split. The seed changes only weight initialisation, batch order and augmentation.

### Comparison and analysis

- **Accuracy:** the fine-tuned ResNet18 is best (0.9076 on both seeds), followed by the frozen ResNet18 (0.8899) and the CNN from scratch (0.30-0.35). All are far above the trivial baseline (0.0272).
- **Macro Precision:** fine-tuned 0.911-0.913, frozen 0.903, CNN about 0.37. Precision exceeds recall for every model, most clearly for the CNN, which suggests some classes are predicted rarely. 
- **Macro Recall:** fine-tuned 0.907, frozen 0.890, CNN 0.297-0.349. Recall is almost identical to accuracy because the classes are balanced.
- **Macro F1:** fine-tuned 0.907, frozen 0.889, CNN 0.286-0.319.
- **Computational Cost:** the frozen ResNet18 trains in about 34 minutes, the fine-tuned one in 55-64 minutes, and the CNN needs over two hours while performing much worse. Fine-tuning adds about 8.4 million trainable parameters over the frozen model for about 1.8 points of validation accuracy. 
- **Consistency:** the fine-tuned model is identical on both seeds. The CNN differs by about 5 points between seeds (0.349 vs 0.296), so a single CNN number is unreliable.
- **Training behaviour:** the fine-tuned ResNet18 reaches train loss about 0.13-0.15 against validation loss about 0.28, a mild overfit with validation loss flattening after about epoch 20. The CNN is underfitting: its train loss is still about 2.2 and falling at epoch 50, and its validation loss is noisy (a spike to 4.30 at epoch 31, seed 67).

### Final model recommendation

**Recommended model:** ResNet18 fine-tuned 

**Reason:** it has the best accuracy and F1 on validation and the best test result so far (0.8839 accuracy, 0.8836 F1), it is stable across seeds, and it trains in about half the time of the CNN. The frozen ResNet18 is a cheaper alternative (about 34 minutes, 18,981 trainable parameters) at a cost of about 2 points of validation accuracy.

## 3. Confusion Matrix and Error Analysis

A confusion matrix is used to investigate which pet breeds the model classifies correctly and which breeds it frequently confuses.

### Confusion matrix

Final model (ResNet18 fine-tuned, seed 67):

![ResNet fine-tuned confusion matrix](images/resnet_fine_tune_confusion_matrix_67.png)

Other plots, all seed 67:

| Model | Loss curve | Confusion matrix |
|---|---|---|
| CNN from Scratch | `images/loss_curve_cnn_67.png` | `images/CNN_confusion_matrix_67.png` |
| ResNet18 Frozen | `images/resnet_frozen_67.png` | `images/resnet_frozen_confusion_matrix_67.png` |
| ResNet18 Fine-Tuned | `images/resnet_fine_tune_67.png` | `images/resnet_fine_tune_confusion_matrix_67.png` |



### Per-class performance

| Pet Class | Precision | Recall | F1 Score | Support |
|---|---:|---:|---:|---:|
| `[]` | | | | |

Not finished

[]

### Misclassification analysis

The analysis will investigate:

- Which pet breeds are most frequently confused with one another. `[Not Accomplished]`
- Whether visually similar breeds are more difficult to distinguish. `[Not Accomplished]`
- Whether image backgrounds, lighting, or object positioning affect predictions. `[Not Accomplished]`
- Whether the model performs worse on particular classes. `[Not Accomplished]`

### Misclassified image gallery

`[VERIFY: no code exists for this yet. Show actual class, predicted class and confidence for incorrectly classified test images.]`

---

# Part B: Method and Setup

## 4. Dataset

**Dataset:** Oxford-IIIT Pet Dataset

The dataset contains images of cats and dogs belonging to 37 different pet categories. Each image is associated with a class label representing its pet breed.

### Dataset organization

The project uses the official dataset splits:

- `trainval`: Training and validation data.
- `test`: Official held-out test data.

| Dataset | Number of Images |
|---|---:|
| Official trainval | 3,680 |
| Official test | 3,669 |
| Total | 7,349 |

### Dataset splitting

A stratified 80/20 split is applied to the official `trainval` dataset.

| Configuration | Value |
|---|---:|
| Training proportion | 80% |
| Validation proportion | 20% |
| Random state | 67 |
| Training samples | 2,944 |
| Validation samples | 736 |
| Official test samples | 3,669 |
| Batch size | 32 |
| Batches (train / validation / test) | 92 / 23 / 115 |

Stratification preserves the distribution of pet classes across the training and validation subsets. The official test dataset remains separate and is reserved for final evaluation. The same split is used across all model comparisons.

### Dataset attribution

The Oxford-IIIT Pet Dataset was introduced by Parkhi et al. (2012).

**Reference:** Parkhi, O. M., Vedaldi, A., Zisserman, A., and Jawahar, C. V. (2012). *Cats and Dogs*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

Dataset source: [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)

The original dataset images remain subject to their respective copyright and licensing conditions. The dataset is downloaded separately and is not committed to this repository.

## 5. Data Preparation and Preprocessing

### Image resizing

The training pipeline (defined in `model/data.py`) applies, in order:

1. `Resize(256)`
2. `CenterCrop(224)`
3. `RandomHorizontalFlip()`
4. `ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.5)`
5. `RandomRotation(10)`
6. `ToTensor()`
7. `Normalize` with the pretrained ResNet18 mean and standard deviation
8. `RandomErasing(p=0.3)`

The validation and test datasets use deterministic preprocessing through `ResNet18_Weights.DEFAULT.transforms()`.

### Data augmentation

| Transformation | Setting | Purpose |
|---|---|---|
| Random Horizontal Flip | p = 0.5 | Introduces horizontal variations. |
| Color Jitter | brightness, contrast, saturation 0.3; hue 0.5 | Changes colour properties. |
| Random Rotation | up to 10 degrees | Introduces small rotational variations. |
| Random Erasing | p = 0.3 | Randomly removes image regions to improve robustness. |

Validation and test images do not use random augmentation.

### Normalization

The pretrained ResNet18 weights provide the normalization parameters, and the same configuration is applied during training, validation and testing. This is also used for the CNN trained from scratch.

### Data leakage prevention

1. The official test dataset is kept separate from training and validation.
2. Validation data is used for model selection and hyperparameter tuning.
3. Random data augmentation is applied only to training images (the training and validation datasets are separate objects over the same images, wrapped in `Subset` with the same split indices).
4. Validation and test transformations are deterministic.
5. The same dataset split is reused across model comparisons.

## 6. Model Architectures

### 6.1 Trivial Baseline

`DummyClassifier(strategy="most_frequent")` predicts the majority class for every image.

- Training: none.
- Trainable parameters: 0.
- **Results (validation):** accuracy 0.0272, macro precision 0.0007, macro recall 0.0270, macro F1 0.0014.

### 6.2 CNN from Scratch

A custom CNN (`PetCNN`, `model/train.py`) learns its image features entirely from the training dataset. Every convolution is 3x3 and followed by Batch Normalization and ReLU.

| Layer | Configuration |
|---|---|
| Convolution 1 | 3 to 32 channels, then Max Pooling |
| Convolution 2 | 32 to 32 channels |
| Convolution 3 | 32 to 64 channels, then Max Pooling |
| Convolution 4 | 64 to 128 channels, then Max Pooling |
| Convolution 5 | 128 to 256 channels |
| Convolution 6 | 256 to 256 channels, then Adaptive Average Pooling |
| Fully Connected 1 | 256 to 128 |
| Dropout | 0.3 |
| Output Layer | 128 to 37 |

**Training configuration:**

| Parameter | Value |
|---|---:|
| Optimizer | SGD |
| Learning rate | 1e-3 |
| Momentum | 0.9 |
| Weight decay | 0.0001 |
| Dropout | 0.3 |
| Number of classes | 37 |
| Maximum epochs | 50 |
| Batch size | 32 |

### 6.3 ResNet18 with Frozen Backbone

- Pretrained `ResNet18_Weights.DEFAULT`; all backbone parameters frozen.
- The original classification layer is replaced with a new `Linear(512, 37)`, the only trainable layer (18,981 parameters).
- BatchNorm layers stay in eval mode during training.
- SGD, learning rate 0.001, momentum 0.9, weight decay 0.001, 40 epochs.

### 6.4 ResNet18 with Fine-Tuning

The final residual block (`layer4`) and the classification layer are trained; earlier layers remain frozen.

| Component | Training Status |
|---|---|
| Initial convolution and BatchNorm | Frozen |
| Layer 1 | Frozen |
| Layer 2 | Frozen |
| Layer 3 | Frozen |
| Layer 4 | Trainable |
| Fully connected layer | Trainable |

| Parameter | Value |
|---|---:|
| Optimizer | SGD |
| Learning rate | 0.001 |
| Momentum | 0.9 |
| Weight decay | 0.001 |
| Output classes | 37 |
| Epochs | 60 (seed 67 ran all 60, seed 120 stopped early at 50) |

## 7. Training Configuration

All models use the same training and validation split. Training and validation losses are monitored each epoch, and the best checkpoint is selected by validation loss.

### Training environment

| Component | Configuration |
|---|---|
| Framework | PyTorch 2.14.1, torchvision 0.29.2 |
| Programming Language | Python 3.12 |
| Operating System | Windows 11 |
| Local Hardware | AMD Ryzen 7 5700X, CPU only  |
| CI Environment | GitHub Actions |
| CI Runner | Ubuntu Latest |

### Training details

| Model | Epochs | Batch Size | Optimizer | Learning Rate |
|---|---:|---:|---|---:|
| CNN from Scratch | 50 | 32 | SGD | 1e-3 |
| ResNet18 Frozen | 40 | 32 | SGD | 1e-3 |
| ResNet18 Fine-Tuned | 60 | 32 | SGD | 1e-3 |

Early stopping uses patience = 10: training stops if validation loss has not improved for 10 consecutive epochs.

| Run | Epochs run | Best val loss (epoch) | Early stop |
|---|---:|---|---|
| CNN, seed 67 | 50 | 2.2166 (47) | no |
| CNN, seed 120 | 50 | 2.2114 (49) | no |
| ResNet18 frozen, seed 120 | 40 | 0.3457 (39) | no |
| ResNet18 fine-tuned, seed 67 | 60 | 0.2756 (54) | no |
| ResNet18 fine-tuned, seed 120 | 50 | 0.2732 (40) | yes, at epoch 50 |


## 8. Evaluation Metrics

The final models are evaluated using the official test dataset (validation numbers above are for model development).

- **Accuracy:** proportion of correctly classified images.
- **Macro Precision:** precision per class, averaged equally.
- **Macro Recall:** recall per class, averaged equally.
- **Macro F1:** F1 per class, averaged equally.

Macro averaging gives each of the 37 classes equal importance.

### Additional evaluation

- Confusion matrix.
- Per-class precision, recall, and F1.
- Misclassified images.
- Training time.
- Number of trainable parameters.
- Checkpoint size.
- CPU inference time.

### Final evaluation procedure

1. Load the selected model checkpoint.
2. Recreate the model architecture.
3. Load the checkpoint using `torch.load(..., weights_only=True)`.
4. Apply the deterministic test preprocessing pipeline.
5. Generate predictions using the official test dataset.
6. Calculate the evaluation metrics.
7. Save the evaluation results.

The evaluation process must not retrain the model or use the test dataset for model selection. `python -m model.cli --evaluate` builds the fine-tuned ResNet18 only; the CNN and frozen ResNet18 are evaluated with `model/train_test.py` and `model/ResNet-test.py`.

## 9. Checkpointing and Resuming Training

Two checkpoint files are maintained per model:

| Model | Best validation loss | Latest training state |
|---|---|---|
| ResNet18 fine-tuned | `best_model_ResNet_fine_tune_{seed}.pth` | `latest_model_ResNet_fine_tune_{seed}.pth` |
| ResNet18 frozen | `best_model_ResNet_frozen_{seed}.pth` | `latest_model_ResNet_frozen_{seed}.pth` |
| Custom CNN | `best_model_{seed}.pth` | `latest_model_{seed}.pth` |

The training checkpoints contain the model state dictionary, optimizer state dictionary, current epoch, best epoch, best validation loss and number of epochs without improvement. When training is resumed (`--resume`), the latest checkpoint is loaded and training continues from the previously completed epoch.

The `*_eval.py` scripts additionally save a weights-only file at the end of training (for example `best_model_67_ResNet_fine_tune.pth`).

### Checkpoint loading

`torch.load(checkpoint_path, weights_only=True, map_location="cpu")`

### Released checkpoint

The selected trained model is published as a GitHub Release asset.

**Release URL:** <https://github.com/fafams-main/pytorch-week-3/releases> (CI downloads from tag `0.0.1`: `https://github.com/fafams-main/pytorch-week-3/releases/download/0.0.1/best_model_67_ResNet_fine_tune.pth`)

**Checkpoint filename:** `best_model_67_ResNet_fine_tune.pth`

The evaluation command loads the released checkpoint rather than retraining the model.

## 10. Reproducibility and CI

GitHub Actions verifies that important parts of the training and evaluation pipeline work. The workflow (`.github/workflows/ci.yml`, run on pushes to `main`, pull requests and manual dispatch):

1. Installs dependencies (CPU PyTorch).
2. Downloads and caches the Oxford-IIIT Pet dataset.
3. Runs `python -m pytest -v tests` (8 tests).
4. Generates the train/validation split twice and checks the two files are identical.
5. Checks that train and validation indices do not overlap.
6. Runs a short smoke training.
7. Downloads the released checkpoint.
8. Evaluates it on the official test set.
9. Compares the measured **precision** with 0.8885 using a tolerance of 0.002 (settings in `[tool.reproduce]` in `pyproject.toml`).

The dataset is downloaded with the torchvision loader and is not committed to the repository.

### Smoke training

**Smoke test configuration:** `python -m model.cli --smoke` trains the fine-tuned ResNet18 for **2 epochs**. 

### Reproducibility checks

- Repeated split generation produces identical indices.
- Training and validation indices do not overlap.
- The official test set remains separate.
- The model can complete smoke training.
- The released checkpoint can be loaded.
- The evaluation metric remains within the configured tolerance.

### Running the project

Run commands from the project root directory (`pytorch-week-3`). On Linux or macOS use `python` instead of `py`.

```bash
pip install -r requirements.txt
```

Download the dataset once (the code uses `download=False`):

```bash
py -c "from torchvision import datasets; datasets.OxfordIIITPet(root='data', split='trainval', download=True); datasets.OxfordIIITPet(root='data', split='test', download=True)"
```

Generate the dataset split:

```bash
py -m model.data --split --out split.json
```

Run a smoke test:

```bash
py -m model.cli --smoke
```

Train the fine-tuned ResNet18:

```bash
py -m model.cli --train --seed 67 --epochs 60
```

Evaluate the released checkpoint on the test set:

```bash
py -m model.cli --evaluate --checkpoint best_model_67_ResNet_fine_tune.pth --metrics-out metrics.json
```

Train, evaluate on validation and plot the other models:

```bash
py -m model.train_eval              # trivial baseline and CNN (50 epochs in the logs)
py -m model.ResNet_eval             # frozen ResNet18 (40 epochs)
py -m model.resnet_fine_tune_eval   # fine-tuned ResNet18 (60 epochs)
```

Evaluate the CNN or frozen ResNet18 on the test set:

```bash
py -m model.train_test
py -m model.ResNet-test
```

## 11. Experiment Tracking

### Experiment log

| Experiment | Description | Status |
|---|---|---|
| Dataset exploration | Investigated dataset structure and class distribution | Completed |
| Dataset splitting | Created stratified 80/20 train-validation split | Completed |
| Data augmentation | Flip, colour jitter, rotation, random erasing | Implemented |
| CNN from Scratch | Custom CNN, seeds 67 and 120 | Completed |
| ResNet18 Frozen | Pretrained ResNet18, frozen backbone, seed 120 | Completed  |
| ResNet18 Fine-Tuning | Unfroze layer4 and classification layer, seeds 67 and 120 | Completed |
| Multi-seed comparison | Seeds 42, 67 and 120 | In progress: seed 42 CNN is missing  |
| Confusion matrix | Generated for all three models (validation split, seed 67) | Completed |
| Per-class evaluation | Per-class precision, recall, F1 | [ not done]` |
| Misclassification analysis | Investigated incorrectly classified images | `[not done]` |
| Checkpoint resuming | Implemented and covered by `tests/test_train.py` | Completed |
| CI reproducibility | Automated split, smoke training, and checkpoint evaluation | Implemented |

---

# Part C: Problems and Conclusion

## 12. Problems Encountered (Failed Runs)

### 12.1 CPU Training Time

**Problem:** training on a CPU took far longer than expected.

**Investigation:** the CNN needed 127.6-132.8 minutes for 50 epochs (about 155 s per epoch), the fine-tuned ResNet18 55-64 minutes for 50-60 epochs and the frozen ResNet18 34 minutes for 40 epochs. An early CNN run took about 110 s per epoch before the network and augmentation were changed. 

**Solution or current status:** no GPU is used. The CI smoke test is limited to 2 epochs, and early stopping (patience 10) is enabled.

### 12.2 Data Loading and Dataset Splitting

**Problem:** `model/data.py` and `model/dataloader.py` loaded the dataset and built the data loaders when imported, so importing them failed wherever `data/` did not exist (the CI runner).

**Solution:** the import-time calls were removed, and CI now downloads and caches the dataset before running tests. A mismatch in the split file keys (`validation` vs `val`) that broke the CI reproducibility check was fixed (PR #7). 

### 12.3 CNN Training Performance

**Problem:** the CNN performed poorly. An early run barely left chance level (loss about 3.6 falling to about 3.15 after 46 epochs, about 27% validation accuracy; ln 37 is about 3.61). Later runs with a deeper network and stronger augmentation reached 0.35 (seed 67) and 0.30 (seed 120) validation accuracy, with train loss still about 2.2 and falling at epoch 50 and noisy validation loss.

**Investigation:** a different earlier run overfit (train loss about 0.2 against validation loss about 2.2-2.5), which led to adding colour jitter and random erasing. 

**Result:** transfer learning is far better on this small dataset (about 3,000 training images, 37 fine-grained classes). The CNN remains undertrained at 50 epochs; more epochs or a learning-rate schedule are untested.

### 12.4 ResNet18 Training

**Problem:** with a frozen backbone the BatchNorm layers must not update their running statistics.

**Solution:** the backbone is kept in eval mode during training, and for fine-tuning only `layer4` and `fc` are put in train mode. Fine-tuning gave about 1.8 points more validation accuracy than the frozen backbone.

### 12.5 Checkpoint and CI Issues

**Problem:** the first CI run failed with 5 collection errors: `Dataset not found` (import-time dataset loading) and `attempted relative import with no known parent package` for `model/train_test.py` and `model/resnet_fine_tune_test.py`, which pytest collected as tests although they are evaluation scripts.

**Solution:** the workflow downloads and caches the dataset, and runs `pytest tests` only.

## 13. Conclusion

This project compares a trivial baseline, a custom CNN trained from scratch, a frozen pretrained ResNet18, and a partially fine-tuned ResNet18 for classifying 37 pet categories.

Transfer learning clearly outperforms learning from scratch. On the validation split, the fine-tuned ResNet18 reaches 0.9076 accuracy on both seeds, the frozen ResNet18 0.8899, and the CNN only 0.30-0.35 (trivial baseline: 0.027). The CNN also needed more than twice as long to train as the fine-tuned ResNet18.

**Best-performing model:** ResNet18 fine-tuned at seed 67

**Best test accuracy:** 0.8839

**Best macro F1:** 0.8836

**Recommended model:** ResNet18 fine-tuned 

**Reason for recommendation:** best accuracy and F1, stable across seeds, and about half the training time of the CNN; the frozen ResNet18 is a cheaper alternative with about 2 points lower validation accuracy. 

The objective is not simply to achieve the highest accuracy. It is to determine which model provides the most effective and reproducible solution while considering the computational resources required to train and deploy it.

---

## 14. Project Structure

```text
pytorch-week-3/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── images/
│   ├── CNN_confusion_matrix_67.png
│   ├── loss_curve_cnn_67.png
│   ├── resnet_fine_tune_67.png
│   ├── resnet_fine_tune_confusion_matrix_67.png
│   ├── resnet_frozen_67.png
│   └── resnet_frozen_confusion_matrix_67.png
│
├── data/                           # downloaded dataset, not committed
│   └── oxford-iiit-pet/
│
├── model/
│   ├── data.py                     # transforms, dataset, split, split export
│   ├── dataloader.py               # train/val/test DataLoaders
│   ├── cli.py                      # --smoke / --train / --evaluate
│   ├── train.py                    # PetCNN (CNN from scratch)
│   ├── train_eval.py               # CNN run, metrics, plots, trivial baseline
│   ├── train_test.py               # CNN test-set evaluation
│   ├── ResNet.py                   # ResNet18, frozen backbone
│   ├── ResNet_eval.py              # frozen ResNet run, metrics, plots
│   ├── ResNet-test.py              # frozen ResNet test-set evaluation
│   ├── resnet_fine_tune_train.py   # ResNet18, layer4 + fc fine-tuned
│   ├── resnet_fine_tune_eval.py    # fine-tuned run, metrics, plots
│   └── resnet_fine_tune_test.py    # fine-tuned test-set evaluation
│
├── tests/
│   ├── test_data.py
│   ├── test_dataloaders.py
│   └── test_train.py
│
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── README.md
└── .gitignore
```

Additional files, such as experiment logs, split indices, generated plots, and saved checkpoints, are maintained as the project develops. The dataset and generated training artifacts should not be committed unless they are intentionally included as release assets.

## 15. AI Assistance

ChatGPT and Claude were used as learning and debugging assistants throughout this project.

Assistance included:

- Explaining PyTorch concepts and model training.
- Explaining convolutional neural networks and transfer learning.
- Explaining pretrained ResNet18 and fine-tuning.
- Debugging errors in data loading and preprocessing.
- Explaining data augmentation and normalization.
- Explaining checkpoint saving and resuming logic.
- Helping understand pytest and test failures, and fixing the CI workflow.
- Debugging implementation and asking help suggesting areas to investigate.
- Helping format and organize the README.
- Providing boilerplate for plotting and CI configuration.

## 16. References

1. Parkhi, O. M., Vedaldi, A., Zisserman, A., and Jawahar, C. V. (2012). *Cats and Dogs*. IEEE Conference on Computer Vision and Pattern Recognition (CVPR).
2. [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/)
3. [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
4. [Torchvision Documentation](https://pytorch.org/vision/stable/index.html)
5. [ResNet18 Documentation](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

---

This change is used as a dummy for pull request