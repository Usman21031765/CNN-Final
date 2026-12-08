# Tomato Leaf Disease Detection

Image classification of tomato leaves into 10 classes (9 problems and healthy leaves), using transfer learning with MobileNetV3-Large in TensorFlow/Keras.

**Test accuracy: 96.5%** on 1,000 images.

Notebook: `Tomato_Disease_Detection_v2.ipynb`

## Classes

Bacterial spot, Early blight, Late blight, Leaf mold, Septoria leaf spot, Spider mites, Target spot, Yellow leaf curl virus, Mosaic virus and Healthy.

## Data

The images are from the PlantVillage dataset: single leaves on plain backgrounds. The dataset is not included in this repository.

| Split | Images | Source folder |
|---|---|---|
| Training | 7,000 | `train/` (70%) |
| Validation | 3,000 | `train/` (30%) |
| Test | 1,000 (100 per class) | `val/` |

Despite its name, the `val/` folder is used only as the test set. Images are resized to 224 × 224.

## Method

1. **Augmentation (training only):** flips, rotation, zoom, contrast and brightness changes.
2. **Stage 1:** ImageNet-pretrained MobileNetV3-Large kept frozen while a new classification head is trained (10 epochs, learning rate 0.001).
3. **Stage 2:** the top 60 backbone layers are unfrozen, except batch normalisation layers, and fine-tuned (20 epochs, learning rate 0.00001).
4. **Training controls:** label smoothing (0.1), early stopping, learning-rate reduction and model checkpoints.

## Results

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Bacterial spot | 0.971 | 0.990 | 0.980 |
| Early blight | 0.989 | 0.900 | 0.942 |
| Late blight | 0.980 | 0.980 | 0.980 |
| Leaf mold | 0.980 | 0.970 | 0.975 |
| Septoria leaf spot | 0.907 | 0.970 | 0.937 |
| Spider mites | 0.917 | 0.990 | 0.952 |
| Target spot | 0.950 | 0.950 | 0.950 |
| Yellow leaf curl virus | 1.000 | 0.950 | 0.974 |
| Mosaic virus | 0.990 | 0.950 | 0.969 |
| Healthy | 0.980 | 1.000 | 0.990 |

An earlier version, a CNN trained from scratch, scored about 89% on the test folder. Its test images were randomly augmented, so the comparison is approximate.

## Extra features

**Confidence threshold.** Predictions below 0.70 confidence are shown as "Uncertain - retake photo". On the test set, this flags 18.4% of images, and accuracy on the remaining images is 99.4%.

**Grad-CAM.** Heatmaps show which parts of a leaf influenced a prediction.

**TensorFlow Lite export.** A float16 model of about 6 MB. It agreed with the Keras model on all 20 images checked. Input is a 224 × 224 RGB float32 image with pixel values from 0 to 255.

## Limitations

- The model has not been tested on real field photos, so performance on farms is unknown.
- The confidence threshold was examined on the test set, so the 99.4% figure may be optimistic.
- The data was not checked for duplicate or near-identical images across the splits.
- The model always chooses among the 10 classes. It has no "not a tomato leaf" class, and the threshold may not reject unrelated photos.

## How to run

1. Open the notebook in Google Colab and select a T4 GPU runtime.
2. Put the dataset in Google Drive at `MyDrive/Colab_Notebooks/tomato/`, with `train/` and `val/` folders, each containing one subfolder per class.
3. Run all cells from top to bottom.

Models and labels are saved to `MyDrive/Colab_Notebooks/tomato_outputs/`.

The saved results were produced with TensorFlow 2.21.0 and Keras 3.13.2. The notebook also uses NumPy, Matplotlib and scikit-learn.

## Future work

- Choose the confidence threshold on the validation set.
- Test on real field photos.
- Check for duplicate images across the splits.
- Add a "not a tomato leaf" class.
