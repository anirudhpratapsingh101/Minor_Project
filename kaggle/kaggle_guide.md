# How to Run NeuralMRI on Kaggle (TPU / GPU Guide)

This guide walks you through running the **MRI Scan Compression (INR) & Automated Radiology Report Generation** pipeline on Kaggle using free **TPU v3-8** or **GPU (T4 / P100)** accelerators.

---

## 1. Create a New Kaggle Notebook
1. Go to [kaggle.com](https://www.kaggle.com) and log in.
2. Click **+ Create** > **New Notebook**.
3. In the right-hand panel (**Notebook Options**):
   - **Accelerator**:
     - For PyTorch with high VRAM: Select **GPU T4 x2** or **GPU P100** (Recommended for easiest PyTorch setup).
     - For TPU: Select **TPU VM v3-8**.
   - **Internet**: Toggle **On** (required to download packages & datasets).

---

## 2. Upload the Provided Notebook
- In your Kaggle notebook, click **File** > **Import Notebook**.
- Select `kaggle/mri_inr_tpu_pipeline.ipynb` from this repository.
- Alternatively, you can copy-paste the cells directly into your notebook.

---

## 3. Attach Datasets (Optional Real Clinical Data)
If you want to train and benchmark on real clinical MRI data (beyond the built-in 3D brain generator):
1. In the right-hand panel, click **+ Add Input**.
2. Search for:
   - **`BraTS2020`** (Brain Tumor Segmentation Challenge) or **`fastMRI`**.
   - Or search for **`OASIS-1 Brain MRI`**.
3. Click the **+** button to attach it to your notebook.

---

## 4. What the Kaggle Pipeline Does
1. **Device Detection**: Automatically detects and leverages CUDA GPU or PyTorch XLA TPU.
2. **3D Volumetric Compression**:
   - Compresses full 3D volumetric MRI scans ($128 \times 128 \times 64$ voxels = over 1,000,000 continuous coordinates).
   - Achieves **15x to 35x compression ratio** with $>38\text{ dB PSNR}$.
3. **Weight Quantization**: Converts SIREN network weights into FP16 and INT8 formats with disk byte measurement.
4. **Deep Learning Segmentation (U-Net)**: Segments pathological tissue (enhancing tumor, edema, necrosis).
5. **Report Generation**: Renders complete clinical radiology reports with quantitative volumetrics ($cm^3$) and RSNA/ACR disclaimers.
6. **Ablation Studies & Plots**: Generates PSNR vs. Compression Ratio trade-off curves and error heatmaps.
