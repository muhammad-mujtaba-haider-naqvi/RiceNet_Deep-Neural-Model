# RiceNet

RiceNet is an academic research prototype for four-class rice leaf condition classification. **Home**, **AI Scanner**, **Performance**, and **Research** share a single Streamlit app. Scanner inference runs locally with the original trained model. The research charts and example gallery use saved notebook results.

## Run locally

AI Scanner inference requires a separate copy of the trained checkpoint. Place the original `ricenet_final.keras` beside `app.py`. The scanner verifies its SHA-256 against `final_model_config.json` before loading it. Home, Performance, and Research use the saved notebook results.

The scanner uses TensorFlow 2.21.0 and Keras 3.15.1, matching the notebook runtime and saved checkpoint metadata. Windows CPU inference requires a 64-bit Python installation.

From this folder in PowerShell, using Python 3.13:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Home opens at the root. The other routes are `/scanner`, `/performance`, and `/research`. TensorFlow and the checkpoint load when the user first analyzes a valid upload.

## Scanner

Upload a JPG, JPEG, or PNG up to 10 MB, then choose **Analyze Image**. The scanner corrects EXIF orientation, converts to RGB, resizes to 384 × 384 with Pillow Lanczos, and uses antialiased TensorFlow bilinear interpolation to produce a 224 × 224 float32 input. The ConvNeXt backbone normalizes the input internally. The output order is Brown Spot, Healthy, Hispa, and Leaf Blast.

The scanner uses the seed-7, epoch-21 ConvNeXt-Tiny checkpoint and its four-way softmax output. Grad-CAM uses the final 7 × 7 × 768 backbone features and the predicted class logit. Adjusting opacity reuses the saved heatmap. **Download Analysis Report** exports a self-contained HTML report with the uploaded image, class scores, model details, and the visible overlay when available. The report can be opened locally or printed to PDF from a browser.

Run the upload, preprocessing, and local checkpoint tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The checkpoint smoke test uses a rice leaf crop from the saved notebook figure. It checks local inference and Grad-CAM on that rendered sample. Direct comparison with Colab scores requires the original test image bytes.

## Research data

[data/research_results.json](data/research_results.json) records the source notebook cells for the split counts, selected checkpoint, training history, validation experiments, and final test results. The confusion matrix was transcribed from cell 46. Class and aggregate scores were recalculated from those counts and checked against cell 45. The frozen-stage history uses the precision of cell 38's training logs. Fine-tuning uses the table saved in cell 40.

Cell 2 starts from the previously cleaned dataset. Dataset provenance, pre-cleaning totals, and the duplicate removal count remain unavailable in the supplied files.
