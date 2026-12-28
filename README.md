**CNN-Based Casting Defect Detection**
Binary image classifier that flags defective metal castings (submersible pump impellers) using a CNN built in TensorFlow/Keras.

**Dataset**
Kaggle
Real-life industrial dataset of casting product 
(https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)
7,348 images, 300x300, two classes: defective and ok. Not included here due to size.
Train: Defective 3758, Ok 2,875
Test: Defective 453, Ok 262


**Approach**
Preprocessing: resize to 128x128, grayscale, normalize to 0-1, 80/20 train/validation split
Augmentation: rotation, shifts, zoom, horizontal flip (training data only)
Model: 3 Conv2D + MaxPooling blocks (32, 64, 128 filters), GlobalAveragePooling, Dense(64), Dropout(0.5), sigmoid output
Training: Adam, binary cross-entropy, EarlyStopping + ModelCheckpoint
Comparison: baseline CNN with no augmentation or dropout


**Results**
Results come from a single run and vary between runs (see Key findings).

| Metric | CNN + Augmentation + Dropout | Baseline CNN |
|--|--|--|
| Train accuracy (final epoch) | 96.66% | 99.49% |
| Validation accuracy (final epoch) | 94.65% | 98.94% |
| Validation loss | 0.1456 | 0.0380 |
| Test AUC | 0.992 | 1.0 |
| Epochs run | 30 | 11 (early stopping) |

Main model on the test set (715 images), default threshold 0.5:

| Class | Precision | Recall | F1 | Support |
|--|--|--|--|--|
| Defective | 1.00 | 0.61 | 0.76 | 453 |
| OK | 0.60 | 1.00 | 0.75 | 262 |
| **Accuracy** | | | **0.75** | 715 |

Threshold tuning (main model, test set):

| Threshold | Defect recall | Accuracy |
|--|--|--|
| 0.5 | 0.61 | 0.75 |
| 0.7 | 0.66 | 0.78 |
| 0.8 | 0.69 | 0.80 |

