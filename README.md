# AI-Generated Image Detection

Final project for the Artificial Intelligence course at Unifesp (2026/1). The project trains a binary classifier that tells **real photographs** from **AI-generated images**, using transfer learning on EfficientNet. It also compares three approaches.

The whole pipeline is in one notebook: [`image_analysis.ipynb`](image_analysis.ipynb).

## Results

Results on the held-out test set (5,997 images):

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| EfficientNetB0 (224 px) | 0.679 | 0.657 | 0.749 | 0.700 | 0.750 |
| **EfficientNetB3 (300 px)** | **0.918** | **0.933** | 0.900 | 0.916 | **0.975** |
| B3 embeddings + KNN (k = 15) | **0.921** | 0.921 | **0.921** | **0.921** | 0.964 |

We also tested the models on 20 images they had never seen, from outside the dataset (`quiz_images/`). The results were B0 6/20, **B3 18/20** and B3 + KNN 17/20.

> The B0 model is an earlier baseline. It was trained before a preprocessing fix (see [Notes](#notes)), so its numbers are lower than an up-to-date B0 would give. B0 has not been retrained since the fix.

## Dataset

The dataset is [AI Generated Images vs Real Images](https://www.kaggle.com/datasets/tristanzhang32/ai-generated-images-vs-real-images) (Kaggle, `tristanzhang32`). It has 60,000 images (30,000 real and 30,000 AI-generated) of varying resolutions, some above 100 megapixels.

- The notebook downloads it automatically with `kagglehub`.
- The dataset's own train/test folders are merged and re-split **80 / 10 / 10**, stratified by class (`random_state=42`).
- Before training, every image is fully decoded once, and 12 corrupt files are removed.
- Labels: `0 = REAL`, `1 = FAKE`.

## Method

1. **Input pipeline** (`tf.data`): images are resized to the model's input size and kept as raw `[0, 255]` floats. The training images are augmented with horizontal flips, pad-and-random-crop, and random JPEG re-compression (quality 60–100). The JPEG step stops the model from learning to tell the classes apart by their compression artifacts.
2. **Model**: EfficientNetB3 pretrained on ImageNet, with this classification head on top: global average pooling → BatchNorm → Dense(256) → Dropout(0.3) → Dense(128) → Dropout(0.3) → sigmoid.
3. **Training in two phases**:
   - Phase 1: the base is frozen and only the head is trained (Adam, learning rate 1e-3, up to 10 epochs).
   - Phase 2: the top 30 base layers are unfrozen, with BatchNorm layers kept frozen (Adam, learning rate 1e-5, up to 20 epochs).
   - Both phases use EarlyStopping, ReduceLROnPlateau and ModelCheckpoint, with a batch size of 128.
4. **Evaluation**: the notebook produces a classification report, confusion matrix, ROC/AUC, a gallery of false positives and false negatives, and **Grad-CAM** heatmaps that show which image regions drove each prediction.
5. **Comparisons**:
   - EfficientNetB0 at 224 px versus B3 at 300 px.
   - A KNN branch: 128-dimensional embeddings are taken from B3's second-to-last dense layer, then standardized and reduced to 50 dimensions with PCA. A KNN classifier is fit on them, with `k` chosen on the validation set.
   - The quiz: all three models classify the unseen images in `quiz_images/`.

## Repository layout

```
image_analysis.ipynb   # full pipeline: data → training → evaluation → comparisons → quiz
quiz_images/
  reais/               # 10 real photos   ("reais" = real)
  fakes/               # 10 AI-generated images
models/                # trained weights (gitignored, created by the notebook)
  b0/  b3/             # best_model.keras, final_model.keras
```

## Running it

**Requirements**: Python 3.12 and the following packages.

```bash
pip install tensorflow keras kagglehub scikit-learn pillow matplotlib numpy
# Apple Silicon GPU (optional):
pip install tensorflow-metal
```

Tested with TensorFlow 2.16, Keras 3.9 and scikit-learn 1.6.

**Kaggle access**: `kagglehub` may need Kaggle API credentials. See the [kagglehub docs](https://github.com/Kaggle/kagglehub).

**Running the notebook**: open `image_analysis.ipynb` and run the cells from top to bottom. The cells depend on each other, so run them in order.

- Training takes about 10 minutes per epoch on an Apple M4 Pro GPU. Most of that time goes into decoding the large JPEGs.
- The trained weights are not in the repository. The evaluation, comparison and quiz cells need `models/b3/best_model.keras`, which the training cells create. They also need `models/b0/best_model.keras` for the B0 comparison.

## Notes

- **Input range**: Keras `EfficientNetB*` models normalize their input internally, so images must be fed as raw `[0, 255]` values. Scaling them to `[-1, 1]` first, as an earlier version of this project did, damages the pretrained features. That bug held B3 at about 73 % accuracy until it was fixed. The B0 model still predates the fix, so the notebook evaluates it with `legacy_scale=True`.
- The 300 px B3 model clearly beats the 224 px B0 model. The KNN classifier on B3 embeddings matches the B3 network's own classification head in accuracy, but its AUC is slightly lower.
