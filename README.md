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

ROC comparison (roc_comparison.png)
Confusion matrix (confusion_matrix.png)

**Key findings**
Validation vs test gap: validation accuracy is about 95%, but test accuracy is 75%. Across four runs of this notebook, validation accuracy stayed at roughly 94-97% while test accuracy ranged from 75% to 83%. This suggests the test images were captured under different conditions from the training images, and that test performance is unstable.
Missed defects: at the default 0.5 threshold, about 39% of defective castings are classified as OK. Every part flagged as defective really was defective (precision 1.00), so the model errs toward approving parts. Raising the threshold to 0.8 recovers some defects (recall 0.69) at the cost of more false alarms.
Threshold chosen on test data: the thresholds were compared using the test set, so the improved numbers are optimistic. A cleaner approach is to tune the threshold on validation data.
Augmentation and dropout: in this run the baseline matched or beat the main model on validation accuracy and AUC, so augmentation and dropout gave no measurable benefit on this dataset. The baseline's perfect AUC on a small test set should not be over-trusted.

**Tech stack**
Python, TensorFlow, Keras, scikit-learn, NumPy, Matplotlib, Seaborn, PIL, Google Colab (GPU)

**Files**
`casting_defect.ipynb`: full notebook with outputs
`roc_comparison.png`: ROC comparison chart 
`confusion_matrix.png`: Confusion matrix
`model_summary.png`: Model Summary
`training_curves.png`: Training Curves
