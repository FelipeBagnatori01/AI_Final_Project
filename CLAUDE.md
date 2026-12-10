# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Unifesp AI course final project: binary classification of **real vs AI-generated images**. Everything lives in one Jupyter notebook, `image_analysis.ipynb` (Python 3.12, TensorFlow/Keras, scikit-learn, PIL). There is no package, build system, test suite or linter. You "run" the project by executing notebook cells in order, in the `base` kernel.

## Working with the notebook

- The `.ipynb` is ~11 MB because of embedded output images. Don't read it whole. Inspect cell sources through JSON instead:
  ```bash
  python3 -c "import json;nb=json.load(open('image_analysis.ipynb'));[print(f'--- [{i}] {c[\"cell_type\"]}\n'+''.join(c['source'])) for i,c in enumerate(nb['cells'])]"
  ```
- Edit cells with NotebookEdit, not by hand-editing the JSON.
- Cells share global state and depend on each other: later cells use `path`, `X_*/y_*`, `test_ds`, `model_b3`, `suppress_c_stderr`, `feature_extractor`/`scaler`/`pca`/`knn_final` and similar from earlier cells. Running a cell alone usually fails.
- Full training is slow: about 10 min per epoch on an Apple-silicon Metal GPU, mostly spent decoding large JPEGs. Don't run training cells without asking.

## Pipeline (cell order)

1. **Data**: `kagglehub.dataset_download("tristanzhang32/ai-generated-images-vs-real-images")` downloads 30k real and 30k fake images of variable resolution. The dataset's own train/test folders are merged and re-split 80/10/10 stratified (`random_state=42`). Labels: **0 = REAL, 1 = FAKE**.
2. **Corrupt-file filter**: every image is fully decoded with PIL (threaded), and files that fail are dropped from all splits.
3. **tf.data pipeline**: `load_image` → `ignore_errors` → (train only) flip, pad+random-crop, random JPEG re-encode → batch 128. The JPEG augmentation exists to stop the model from using compression artifacts as a shortcut.
4. **Model**: EfficientNetB3 (ImageNet weights, 300×300) → GAP → BN → Dense256 → Dropout → Dense128 → Dropout → sigmoid.
5. **Two-phase training**: phase 1 trains the head with the base frozen (lr 1e-3). Phase 2 unfreezes the top 30 base layers but keeps BatchNorm frozen (lr 1e-5). Callbacks: EarlyStopping, ReduceLROnPlateau, and ModelCheckpoint to `models/b3/best_model.keras`.
6. **Evaluation**: classification report, confusion matrix, Grad-CAM, FP/FN gallery, ROC.
7. **B0 vs B3 comparison**: loads `models/b0/` (EfficientNetB0 @ 224) and `models/b3/`.
8. **Branch 3**: embeddings from the B3 penultimate Dense(128) layer → StandardScaler → PCA(50) → KNN, with `k` tuned on the validation set.
9. **Quiz**: all three models run on the 20 unseen images in `quiz_images/{reais,fakes}/`.

## Critical invariants

- **Model input must be raw [0, 255] float32.** Keras `EfficientNetB*` contains its own Rescaling/Normalization layers. Never add `/255` or `/127.5 - 1` for current models. This applies to every inference path (`predict_image`, Grad-CAM preprocessing, quiz `_predict_cnn`/`_predict_knn`), not only `load_image`.
- **`legacy_scale=True` exists only for the B0 model**, which was trained before the [0,255] fix and still expects [-1, 1] input. If B0 is retrained with the current pipeline, set `legacy_scale=False` in both the comparison cell and the quiz cell.
- Don't put `steps_per_epoch` back in `model.fit`. The datasets don't repeat, so it exhausts the iterator.
- Each model's image size must match its architecture: B0 = 224, B3 = 300.

## Artifacts

- `models/` (`b0/`, `b3/`, each with `best_model.keras` and `final_model.keras`) and `data/` are gitignored. The trained models exist only locally.
- `quiz_images/` is tracked: the real images are in `reais/`, the fake ones in `fakes/` (Portuguese folder names).
