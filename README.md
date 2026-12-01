# Vehicle Detection App

> **Live demo:** [Open the Streamlit app](https://vehicle-detection-app-fa26ha2zzxeu9rxjkonvxy.streamlit.app/)
> **Kaggle run:** [Run Details](https://www.kaggle.com/code/rodericusifo/yolo11s-vehicle-train?scriptVersionId=375996968)

A Streamlit app for detecting and counting buses, cars, and vans in uploaded road
images. It uses a YOLO model hosted on Hugging Face, lets you adjust confidence
and IoU thresholds, and lets you download the annotated result.

## Run locally on Windows

1. Install [Python 3.10 or newer](https://www.python.org/downloads/) and
   [Git for Windows](https://git-scm.com/download/win).
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/):

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

   Restart PowerShell after installation.
3. Clone the repository and install its locked dependencies:

   ```powershell
   git clone https://github.com/rodericusifo/vehicle-detection-app.git
   cd vehicle-detection-app
   uv sync --locked
   ```

4. Configure the Hugging Face model by copying the example to a local secrets
   file:

   ```powershell
   Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
   ```

   Edit `.streamlit\secrets.toml` with your model repository and filename. Set
   `HF_TOKEN` only if the model repository is private. The secrets file is local
   and should not be committed.
5. Start the app:

   ```powershell
   uv run streamlit run app.py
   ```

   Open the local URL printed in the terminal (usually
   `http://localhost:8501`).

Upload a JPG, JPEG, PNG, or WebP image to view detections and vehicle counts.
