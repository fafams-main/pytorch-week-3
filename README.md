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
| Trivial Baseline | 67 | 0.0272 | 0.0007 | 0.0270 | 0.0014 |
| CNN from Scratch | 67 | 0.3492 | 0.3701 | 0.3494 | 0.3194 |
| CNN from Scratch | 120 | 0.2962 | 0.3708 | 0.2968 | 0.2857 |
| ResNet18 Frozen | 67 | 0.8967 | 0.8969 | 0.9024 | 0.8958 |
| ResNet18 Frozen | 120 | 0.8899 | 0.9034 | 0.8895 | 0.8891 |
| ResNet18 Frozen | 42 | 0.9103 | 0.9105 | 0.9181 | 0.9099 |
| ResNet18 Fine-Tuned | 42 | 0.9239 | 0.9240 | 0.9282 | 0.9244 |
| ResNet18 Fine-Tuned | 67 | 0.9225 | 0.9221|  0.9293 | 0.9074 |
| ResNet18 Fine-Tuned | 120 | 0.9076 | 0.9112 | 0.9075 | 0.9227 |

The trivial baseline predicts one class for every image, so 36 of 37 classes score zero precision and the macro precision is about 0.0007.

### Model comparison (official test set, 3,669 images)

*All final results should be calculated on this held-out test set.*

**CustomCNN**

- Validation samples: 736
- Test images processed: 3,669
- Test images correctly classified: 1,158
- Test accuracy: 0.3156
- Test recall: 0.3157
- Test precision: 0.3485
- Test F1: 0.2962

**Frozen-ResNet**

- Test images processed: 3,669
- Test images correctly classified: 3,163
- Test accuracy: 0.8621
- Test recall: 0.8621
- Test precision: 0.8728
- Test F1: 0.8604

**Fine-tuned-ResNet**

- Test images processed: 3,669
- Test images correctly classified: 3,243
- Test accuracy: 0.8839
- Test recall: 0.8836
- Test precision: 0.8891
- Test F1: 0.8814

### CPU Inference Latency

Inference latency was measured on the CPU using a batch size of 1. Each model performed 10 warm-up predictions followed by 100 timed predictions. The average inference time was reported in milliseconds per image.

| Model | CPU Latency (ms/image) |
|---|---:|
| CNN from Scratch | 13.100 |
| ResNet18 Frozen | 15.161 |
| ResNet18 Fine-Tuned | 15.484 |

### Model cost comparison

Training times are wall-clock on the local CPU (AMD Ryzen 7 5700X).

| Model | Trainable Parameters | Training Time | Checkpoint Size |
|---|---:|---|---|
| CNN from Scratch | ~1,026,181 | 127.6 min (seed 67), 132.8 min (seed 120), 50 epochs each | 21.2 MB |
| ResNet18 Frozen | 18,981 | 34.4 min (seed 120, 40 epochs) | 42.7 MB |
| ResNet18 Fine-Tuned | 8,412,709 | 64.0 min (seed 67, 60 epochs), 55.2 min (seed 120, early stop at epoch 50) | 74.8 MB |

Average time per epoch: CNN about 153–159 s, frozen ResNet about 52 s, fine-tuned ResNet about 64–66 s.

### Multi-seed comparison

To investigate how consistently the models perform, the experiments use at least three random seeds. The table shows **validation accuracy**.

| Model | Seed 42 | Seed 67 | Seed 120 | Mean Accuracy |
|---|---:|---:|---:|---:|
| CNN from Scratch | 0.3682 | 0.3492 | 0.2962 | 0.3378 |
| ResNet18 Frozen | 0.9103 | 0.8967 | 0.8899 | 0.8972 |
| ResNet18 Fine-Tuned | 0.9239 | 0.9076 | 0.9076 | 0.9067 |

The train/validation split always uses `random_state=67` in `data.py`, so every seed uses the same split. The seed changes only weight initialisation, batch order and augmentation.

### Comparison and analysis

- **Accuracy:** Fine-tuned ResNet18 reaches 0.9076 on seeds 67 and 120 (and 0.9239 on seed 42), outperforming frozen ResNet18 and the CNN from scratch (0.30–0.35 on seeds 67 and 120; 0.3682 on seed 42). All are far above the trivial baseline (0.0272).
- **Macro Precision:** Fine-tuned 0.911–0.913 (seeds 67 and 120; 0.9240 on seed 42), frozen 0.897–0.911 across seeds, CNN about 0.37. Precision exceeds recall for every model, most clearly for the CNN, which suggests some classes are predicted rarely.
- **Macro Recall:** Fine-tuned 0.907 (seeds 67 and 120; 0.9282 on seed 42), frozen 0.890–0.918 across seeds, CNN 0.297–0.349. Recall is almost identical to accuracy because the classes are balanced.
- **Macro F1:** Fine-tuned 0.907 (seeds 67 and 120; 0.9244 on seed 42), frozen 0.889–0.910 across seeds, CNN 0.286–0.319.
- **Computational Cost:** Frozen ResNet18 trains in about 34 minutes, fine-tuned ResNet18 in 55–64 minutes, and the CNN needs over two hours while performing much worse. Fine-tuning adds about 8.4 million trainable parameters over the frozen model for about 1.8 points of validation accuracy.
- **Consistency:** Fine-tuned ResNet18 is identical across seeds 67 and 120 (0.9076). The CNN differs by about 5 points between seeds 67 and 120 (0.349 vs. 0.296), so a single CNN number is unreliable.
- **Training behaviour:** Fine-tuned ResNet18 reaches train loss about 0.13–0.15 against validation loss about 0.28, a mild overfit with validation loss flattening after about epoch 20. The CNN is underfitting: its train loss is still about 2.2 and falling at epoch 50, and its validation loss is noisy (a spike to 4.30 at epoch 31, seed 67).

### Final model recommendation

**Recommended model:** ResNet18 fine-tuned

**Reason:** It has the best accuracy and F1 on validation and the best test result (0.8839 accuracy, 0.8814 macro F1), it is stable across seeds, and it trains in about half the time of the CNN. The frozen ResNet18 is a cheaper alternative (about 34 minutes, 18,981 trainable parameters) at a cost of about 2 points of validation accuracy.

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

### Per-class performance for the evaluation set (`resnet_fine_tune`, seed 67)

| Pet Class | Precision | Recall | F1 Score | Support |
|---|---:|---:|---:|---:|
| Abyssinian | 0.9474 | 0.9000 | 0.9231 | 20 |
| American Bulldog | 1.0000 | 0.8000 | 0.8889 | 20 |
| American Pit Bull Terrier | 0.9000 | 0.9000 | 0.9000 | 20 |
| Basset Hound | 0.8571 | 0.9000 | 0.8780 | 20 |
| Beagle | 0.8095 | 0.8500 | 0.8293 | 20 |
| Bengal | 0.6667 | 0.9000 | 0.7660 | 20 |
| Birman | 0.8261 | 0.9500 | 0.8837 | 20 |
| Bombay | 0.9500 | 1.0000 | 0.9744 | 19 |
| Boxer | 0.9000 | 0.9000 | 0.9000 | 20 |
| British Shorthair | 1.0000 | 0.9500 | 0.9744 | 20 |
| Chihuahua | 1.0000 | 0.8500 | 0.9189 | 20 |
| Egyptian Mau | 1.0000 | 0.6842 | 0.8125 | 19 |
| English Cocker Spaniel | 0.9375 | 0.7895 | 0.8571 | 19 |
| English Setter | 0.8636 | 0.9500 | 0.9048 | 20 |
| German Shorthaired | 1.0000 | 1.0000 | 1.0000 | 20 |
| Great Pyrenees | 0.9524 | 1.0000 | 0.9756 | 20 |
| Havanese | 1.0000 | 0.8500 | 0.9189 | 20 |
| Japanese Chin | 1.0000 | 0.9500 | 0.9744 | 20 |
| Keeshond | 0.9500 | 0.9500 | 0.9500 | 20 |
| Leonberger | 0.9048 | 0.9500 | 0.9268 | 20 |
| Maine Coon | 0.9000 | 0.9000 | 0.9000 | 20 |
| Miniature Pinscher | 0.9091 | 1.0000 | 0.9524 | 20 |
| Newfoundland | 0.9000 | 0.9474 | 0.9231 | 19 |
| Persian | 1.0000 | 0.9000 | 0.9474 | 20 |
| Pomeranian | 1.0000 | 1.0000 | 1.0000 | 20 |
| Pug | 1.0000 | 1.0000 | 1.0000 | 20 |
| Ragdoll | 0.8824 | 0.7500 | 0.8108 | 20 |
| Russian Blue | 0.9500 | 0.9500 | 0.9500 | 20 |
| Saint Bernard | 0.8947 | 0.8500 | 0.8718 | 20 |
| Samoyed | 1.0000 | 0.9500 | 0.9744 | 20 |
| Scottish Terrier | 0.9524 | 1.0000 | 0.9756 | 20 |
| Shiba Inu | 0.9500 | 0.9500 | 0.9500 | 20 |
| Siamese | 0.9524 | 1.0000 | 0.9756 | 20 |
| Sphynx | 1.0000 | 1.0000 | 1.0000 | 20 |
| Staffordshire Bull Terrier | 0.7200 | 0.9000 | 0.8000 | 20 |
| Wheaten Terrier | 0.9091 | 1.0000 | 0.9524 | 20 |
| Yorkshire Terrier | 1.0000 | 1.0000 | 1.0000 | 20 |

### Per-class performance for the official test set

| Pet Class | Precision | Recall | F1 Score | Support |
|---|---:|---:|---:|---:|
| Abyssinian | 0.9247 | 0.8776 | 0.9005 | 98 |
| American Bulldog | 0.7213 | 0.8800 | 0.7928 | 100 |
| American Pit Bull Terrier | 0.8039 | 0.4100 | 0.5430 | 100 |
| Basset Hound | 0.9271 | 0.8900 | 0.9082 | 100 |
| Beagle | 0.8333 | 0.9500 | 0.8879 | 100 |
| Bengal | 0.7607 | 0.8900 | 0.8203 | 100 |
| Birman | 0.7850 | 0.8400 | 0.8116 | 100 |
| Bombay | 0.8500 | 0.9659 | 0.9043 | 88 |
| Boxer | 0.9140 | 0.8586 | 0.8854 | 99 |
| British Shorthair | 0.8602 | 0.8000 | 0.8290 | 100 |
| Chihuahua | 0.8654 | 0.9000 | 0.8824 | 100 |
| Egyptian Mau | 0.8866 | 0.8866 | 0.8866 | 97 |
| English Cocker Spaniel | 0.9412 | 0.9600 | 0.9505 | 100 |
| English Setter | 0.9783 | 0.9000 | 0.9375 | 100 |
| German Shorthaired | 0.9143 | 0.9600 | 0.9366 | 100 |
| Great Pyrenees | 0.9697 | 0.9600 | 0.9648 | 100 |
| Havanese | 0.9143 | 0.9600 | 0.9366 | 100 |
| Japanese Chin | 0.9709 | 1.0000 | 0.9852 | 100 |
| Keeshond | 0.9900 | 1.0000 | 0.9950 | 99 |
| Leonberger | 0.9899 | 0.9800 | 0.9849 | 100 |
| Maine Coon | 0.9101 | 0.8100 | 0.8571 | 100 |
| Miniature Pinscher | 0.9474 | 0.9000 | 0.9231 | 100 |
| Newfoundland | 0.9697 | 0.9600 | 0.9648 | 100 |
| Persian | 0.9405 | 0.7900 | 0.8587 | 100 |
| Pomeranian | 0.9320 | 0.9600 | 0.9458 | 100 |
| Pug | 0.9794 | 0.9500 | 0.9645 | 100 |
| Ragdoll | 0.7037 | 0.7600 | 0.7308 | 100 |
| Russian Blue | 0.8966 | 0.7800 | 0.8342 | 100 |
| Saint Bernard | 0.9604 | 0.9700 | 0.9652 | 100 |
| Samoyed | 0.9703 | 0.9800 | 0.9751 | 100 |
| Scottish Terrier | 0.9417 | 0.9798 | 0.9604 | 99 |
| Shiba Inu | 0.9174 | 1.0000 | 0.9569 | 100 |
| Siamese | 0.9231 | 0.8400 | 0.8796 | 100 |
| Sphynx | 0.9300 | 0.9300 | 0.9300 | 100 |
| Staffordshire Bull Terrier | 0.5299 | 0.6966 | 0.6019 | 89 |
| Wheaten Terrier | 0.9684 | 0.9200 | 0.9436 | 100 |
| Yorkshire Terrier | 0.9898 | 0.9700 | 0.9798 | 100 |

### Misclassification analysis

The analysis investigates:

- Which pet breeds are most frequently confused with one another.
- Whether visually similar breeds are more difficult to distinguish.
- Whether image backgrounds, lighting, or object positioning affect predictions.
- Whether the model performs worse on particular classes.

### Top 5 Most Frequently Confused Pet Breeds

Model: `resnet_fine_tune`, seed 67.

#### Validation Set

| Rank | Actual Breed | True Count | Predicted Breed | Misclassified Count |
|---:|---|---:|---|---:|
| 1 | Egyptian Mau | 19 | Bengal | 6 |
| 2 | Ragdoll | 20 | Birman | 4 |
| 3 | American Bulldog | 20 | Staffordshire Bull Terrier | 3 |
| 4 | Beagle | 20 | Basset Hound | 3 |
| 5 | Abyssinian | 20 | Bengal | 2 |

#### Official Test Set

| Rank | Actual Breed | True Count | Predicted Breed | Misclassified Count |
|---:|---|---:|---|---:|
| 1 | American Pit Bull Terrier | 100 | Staffordshire Bull Terrier | 35 |
| 2 | Ragdoll | 100 | Birman | 15 |
| 3 | American Pit Bull Terrier | 100 | American Bulldog | 14 |
| 4 | Russian Blue | 100 | British Shorthair | 12 |
| 5 | Basset Hound | 100 | Beagle | 11 |

### Misclassified image gallery

#### Example 1: Egyptian Mau vs. Bengal

<img src="images/Egyptian_Mau_20.jpg" alt="Egyptian Mau" width="350"> <img src="images/Bengal_3.jpg" alt="Bengal" width="350">

**Reason:** Egyptian Mau and Bengal share similar coat patterns and upright ears that look nearly identical.

#### Example 2: American Pit Bull Terrier vs. Staffordshire Bull Terrier

<img src="images/american_pit_bull_terrier_1.jpg" alt="American Pit Bull Terrier" width="350"> <img src="images/staffordshire_bull_terrier_92.jpg" alt="Staffordshire Bull Terrier" width="350">

**Reason:** Both breeds share similar facial structure, muzzle shape, and muscular torso proportions.

**Conclusion:** The model frequently confuses breeds with similar visual traits, such as coat markings, ear shape, and body structure.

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

### 6.1 Data Auditing: Pretraining Audit

The ResNet18 model uses pretrained ImageNet-1K weights. Comparing the ImageNet class labels against the 37 Oxford-IIIT Pet classes revealed **23 clear breed-label overlaps**, including Beagle, Chihuahua, Boxer, Persian, Siamese, and Yorkshire Terrier.

This indicates that the pretrained model may already have learned useful visual representations for some of the target breeds before fine-tuning. This overlap is acknowledged when interpreting the pretrained models' performance.

### 6.2 Trivial Baseline

`DummyClassifier(strategy="most_frequent")` predicts the majority class for every image.

- **Training:** None
- **Trainable parameters:** 0
- **Validation results:**

| Metric | Score |
|---|---:|
| Accuracy | 0.0272 |
| Macro Precision | 0.0007 |
| Macro Recall | 0.0270 |
| Macro F1 | 0.0014 |

### 6.3 CNN from Scratch

A custom CNN (`PetCNN`, `model/train.py`) learns its image features entirely from the training dataset. Each convolutional layer is followed by Batch Normalization and ReLU activation.

**Architecture overview**

| Layer | Configuration |
|---|---|
| Convolution 1 | 3 → 32 channels, followed by Max Pooling |
| Convolution 2 | 32 → 32 channels |
| Convolution 3 | 32 → 64 channels, followed by Max Pooling |
| Convolution 4 | 64 → 128 channels, followed by Max Pooling |
| Convolution 5 | 128 → 256 channels, followed by Max Pooling |
| Convolution 6 | 256 → 256 channels |
| Adaptive Average Pooling | 256 → 1 × 1 |
| Fully Connected 1 | 256 → 128 |
| Dropout | 0.3 |
| Output Layer | 128 → 37 |

**Layer-by-layer output shapes**

The model receives an input tensor of shape `(N, 3, 224, 224)`, where `N` represents the batch size (e.g., `32`).

| Layer | Output Shape |
|---|---|
| Input | `(N, 3, 224, 224)` |
| Conv1 + BN + ReLU | `(N, 32, 222, 222)` |
| Pool1 | `(N, 32, 111, 111)` |
| Conv2 + BN + ReLU | `(N, 32, 109, 109)` |
| Conv3 + BN + ReLU | `(N, 64, 107, 107)` |
| Pool2 | `(N, 64, 53, 53)` |
| Conv4 + BN + ReLU | `(N, 128, 51, 51)` |
| Pool3 | `(N, 128, 25, 25)` |
| Conv5 + BN + ReLU | `(N, 256, 23, 23)` |
| Pool4 | `(N, 256, 11, 11)` |
| Conv6 + BN + ReLU | `(N, 256, 9, 9)` |
| Adaptive Average Pooling | `(N, 256, 1, 1)` |
| Flatten | `(N, 256)` |
| Linear 1 + ReLU | `(N, 128)` |
| Linear 2 | `(N, 37)` |

**Training configuration**

| Parameter | Value |
|---|---:|
| Optimizer | SGD |
| Learning Rate | 0.001 |
| Momentum | 0.9 |
| Weight Decay | 0.0001 |
| Dropout | 0.3 |
| Number of Classes | 37 |
| Maximum Epochs | 50 |
| Batch Size | 32 |

### 6.4 ResNet18 with Frozen Backbone

- Uses pretrained `ResNet18_Weights.DEFAULT`.
- All backbone parameters are frozen.
- The original classification layer is replaced with a new `Linear(512, 37)` layer.
- Only the new classification layer is trainable, with **18,981 trainable parameters**.
- Batch Normalization layers remain in evaluation mode during training to prevent updates to their running statistics.

**Training configuration**

| Parameter | Value |
|---|---:|
| Optimizer | SGD |
| Learning Rate | 0.001 |
| Momentum | 0.9 |
| Weight Decay | 0.001 |
| Epochs | 40 |
| Trainable Parameters | 18,981 |

### 6.5 ResNet18 with Fine-Tuning

The final residual block (`layer4`) and the classification layer are trained, while the earlier layers remain frozen.

**Layer training status**

| Component | Training Status |
|---|---|
| Initial Convolution and BatchNorm | Frozen |
| Layer 1 | Frozen |
| Layer 2 | Frozen |
| Layer 3 | Frozen |
| Layer 4 | Trainable |
| Fully Connected Layer | Trainable |

**Training configuration**

| Parameter | Value |
|---|---:|
| Optimizer | SGD |
| Learning Rate | 0.001 |
| Momentum | 0.9 |
| Weight Decay | 0.001 |
| Output Classes | 37 |
| Maximum Epochs | 60 |
| Seed 67 | Completed 60 epochs |
| Seed 120 | Stopped early at epoch 50 |

## 7. Training Configuration

All models use the same training and validation split. Training and validation losses are monitored each epoch, and the best checkpoint is selected by validation loss.

### Training environment

| Component | Configuration |
|---|---|
| Framework | PyTorch 2.14.1, torchvision 0.29.2 |
| Programming Language | Python 3.12 |
| Operating System | Windows 11 |
| Local Hardware | AMD Ryzen 7 5700X, CPU only |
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

### Checkpoint F1 Headline

**Macro F1** is used as the headline summary metric for comparing overall model performance because it balances precision and recall across all 37 pet breeds (while CI regression checks compare measured precision against `0.8885` within a `0.002` tolerance).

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

## Running the Project

All commands should be executed from the project root directory (`pytorch-week-3`). On Linux or macOS, replace `py` with `python`.

### Cloning the repository

```bash
git clone https://github.com/fafams-main/qin-pytorch-week-3.git
```

### Environment Setup

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Dataset Preparation

Download the Oxford-IIIT Pet dataset. This only needs to be done once.

```bash
py -c "from torchvision import datasets; datasets.OxfordIIITPet(root='data', split='trainval', download=True); datasets.OxfordIIITPet(root='data', split='test', download=True)"
```

Generate the reproducible training and validation split:

```bash
py -m model.data --split --out split.json
```

### Run a Smoke Test

Before starting a full training run, check that the project can initialize and train for two epochs:

```bash
py -m model.cli --smoke
```

### Train a Model

Use `--train` to train a selected model.

**Train the fine-tuned ResNet18:**

```bash
py -m model.cli --train --model resnet_fine_tune --seed 67 --epochs 60
```

**Train the frozen ResNet18:**

```bash
py -m model.cli --train --model resnet --seed 67 --epochs 40
```

**Train the CNN from scratch:**

```bash
py -m model.cli --train --model petcnn --seed 67 --epochs 50
```

Add `--plot` to generate training and validation loss curves:

```bash
py -m model.cli --train --model resnet_fine_tune --seed 67 --epochs 60 --plot
```

To continue training from the latest saved checkpoint, use `--resume`:

```bash
py -m model.cli --train --model resnet_fine_tune --seed 67 --epochs 60 --resume
```

### Evaluate on the Validation Set

Use `--evaluate` to evaluate a saved checkpoint on the validation set.

```bash
py -m model.cli --evaluate --model resnet_fine_tune --checkpoint best_model_67_ResNet_fine_tune.pth
```

Add `--matrix` to generate a confusion matrix:

```bash
py -m model.cli --evaluate --model resnet_fine_tune --checkpoint best_model_67_ResNet_fine_tune.pth --matrix
```

### Evaluate on the Official Test Set

Use `--test` to evaluate a saved checkpoint on the official test set.

```bash
py -m model.cli --test --model resnet_fine_tune --checkpoint best_model_67_ResNet_fine_tune.pth
```

Save the evaluation metrics to a JSON file using `--metrics-out`:

```bash
py -m model.cli --test --model resnet_fine_tune --checkpoint best_model_67_ResNet_fine_tune.pth --metrics-out metrics.json
```

You can also generate a confusion matrix during testing:

```bash
py -m model.cli --test --model resnet_fine_tune --checkpoint best_model_67_ResNet_fine_tune.pth --metrics-out metrics.json --matrix
```

### CLI Arguments Reference

| Argument | Description |
|---|---|
| `--smoke` | Runs a short two-epoch training test. |
| `--train` | Trains the selected model. |
| `--evaluate` | Evaluates a saved checkpoint on the validation set. |
| `--test` | Evaluates a saved checkpoint on the official test set. |
| `--model` | Selects `petcnn`, `resnet`, or `resnet_fine_tune`. Defaults to `resnet_fine_tune`. |
| `--checkpoint` | Specifies the checkpoint to load for evaluation or testing. |
| `--metrics-out` | Saves evaluation metrics as a JSON file. |
| `--seed` | Sets the random seed. Defaults to `67`. |
| `--epochs` | Sets the maximum number of training epochs. Defaults to `50`. |
| `--resume` | Resumes training from the latest checkpoint. |
| `--matrix` | Generates a confusion matrix during evaluation or testing. |
| `--plot` | Generates training and validation loss curves during training. |

## 11. Experiment Tracking

### Experiment log

| Experiment | Description | Status |
|---|---|---|
| Dataset exploration | Investigated dataset structure and class distribution | Completed |
| Dataset splitting | Created stratified 80/20 train-validation split | Completed |
| Data augmentation | Flip, colour jitter, rotation, random erasing | Implemented |
| CNN from Scratch | Custom CNN, seeds 67 and 120 | Completed |
| ResNet18 Frozen | Pretrained ResNet18, frozen backbone, seed 120 | Completed |
| ResNet18 Fine-Tuning | Unfroze layer4 and classification layer, seeds 67 and 120 | Completed |
| Multi-seed comparison | Seeds 42, 67 and 120 | Completed |
| Confusion matrix | Generated for all three models (validation split, seed 67) | Completed |
| Per-class evaluation | Per-class precision, recall, F1 | Completed |
| Misclassification analysis | Investigated incorrectly classified images | Completed |
| Checkpoint resuming | Implemented and covered by `tests/test_train.py` | Completed |
| CI reproducibility | Automated split, smoke training, and checkpoint evaluation | Implemented |

---

# Part C: Problems and Conclusion

## 12. Problems Encountered (Failed Runs)

### 12.1 CPU Training Time

**Problem:** Training on a CPU took far longer than expected, with full CNN training exceeding a one-hour runtime budget.

**Investigation:** The CNN needed 127.6–132.8 minutes for 50 epochs (about 155 s per epoch), the fine-tuned ResNet18 55–64 minutes for 50–60 epochs, and the frozen ResNet18 34 minutes for 40 epochs. An early CNN run took about 110 s per epoch before the network and augmentation were changed.

**Solution or current status:** No GPU is used. Full CNN runs are not run inside time-bounded CI jobs; instead, the CI smoke test is limited to 2 epochs and early stopping (patience 10) is enabled.

### 12.2 Data Loading and Dataset Splitting

**Problem:** `model/data.py` and `model/dataloader.py` loaded the dataset and built the data loaders when imported, so importing them failed wherever `data/` did not exist (the CI runner).

**Solution:** The import-time calls were removed, and CI now downloads and caches the dataset before running tests. A mismatch in the split file keys (`validation` vs `val`) that broke the CI reproducibility check was fixed (PR #7).

### 12.3 CNN Training Performance

**Problem:** The CNN performed poorly. An early run barely left chance level (loss about 3.6 falling to about 3.15 after 46 epochs, about 27% validation accuracy; $\ln 37 \approx 3.61$). Later runs with a deeper network and stronger augmentation reached 0.35 (seed 67) and 0.30 (seed 120) validation accuracy, with train loss still about 2.2 and falling at epoch 50 and noisy validation loss.

**Investigation:** A different earlier run overfit (train loss about 0.2 against validation loss about 2.2–2.5), which led to adding colour jitter and random erasing.

**Result:** Transfer learning is far better on this small dataset (about 3,000 training images, 37 fine-grained classes). The CNN remains undertrained at 50 epochs; more epochs or a learning-rate schedule are untested.

### 12.4 ResNet18 Training

**Problem:** With a frozen backbone, the BatchNorm layers must not update their running statistics.

**Solution:** The backbone is kept in eval mode during training, and for fine-tuning only `layer4` and `fc` are put in train mode. Fine-tuning gave about 1.8 points more validation accuracy than the frozen backbone.

### 12.5 Checkpoint and CI Issues

**Problem:** The first CI run failed with 5 collection errors: `Dataset not found` (import-time dataset loading) and `attempted relative import with no known parent package` for `model/train_test.py` and `model/resnet_fine_tune_test.py`, which pytest collected as tests although they are evaluation scripts.

**Solution:** The workflow downloads and caches the dataset and runs `pytest tests` only.

## 13. Conclusion

This project compares a trivial baseline, a custom CNN trained from scratch, a frozen pretrained ResNet18, and a partially fine-tuned ResNet18 for classifying 37 pet categories.

Transfer learning clearly outperforms learning from scratch. On the validation split, the fine-tuned ResNet18 reaches 0.9076 accuracy on seeds 67 and 120 (0.9239 on seed 42), the frozen ResNet18 0.8899–0.9049 across seeds, and the CNN only 0.30–0.35 on seeds 67 and 120 (0.3682 on seed 42; trivial baseline: 0.0272). The CNN also needed more than twice as long to train as the fine-tuned ResNet18.

**Best-performing model:** ResNet18 fine-tuned at seed 67
**accuracy:** 0.9225
**recall:** 0.9221
**precision:** 0.9293
**f1:** 0.92270
**Recommended model:** ResNet18 fine-tuned

**Reason for recommendation:** Best accuracy and F1, stable across seeds, and about half the training time of the CNN; the frozen ResNet18 is a cheaper alternative with about 1-2 points lower validation accuracy.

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
│   ├── resnet.py                   # resnet18, frozen backbone
│   ├── resnet_eval.py              # frozen ResNet run, metrics, plots
│   ├── resnet-test.py              # frozen ResNet test-set evaluation
│   ├── resnet_fine_tune_train.py   # resnet18, layer4 + fc fine-tuned
│   ├── resnet_fine_tune_eval.py    # fine-tuned run, metrics, plots
│   └── resnet_fine_tune_test.py    # fine-tuned test-set evaluation
│
├── tests/
│   ├── test_data.py
│   ├── test_dataloaders.py
│   └── test_train.py
│   │── test_preprocessing.py
│   └── test_frozen_layer.py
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