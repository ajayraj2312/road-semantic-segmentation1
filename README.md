# Road Semantic Segmentation in Autonomous Cars

A working prototype that labels every pixel of a road scene — road, lane markings,
sidewalks, vehicles, pedestrians, traffic signs, sky and surrounding scenery — using a
pretrained SegFormer transformer, and shows the result as a colour-coded map and an
overlay on the original photograph.

Built with **Python · Streamlit · PyTorch · OpenCV · SegFormer (Cityscapes)**.

![Dashboard showing the original image, the segmentation map and the colour overlay](docs/preview.jpg)

---

## 1. What it does

| Step | Behaviour |
| --- | --- |
| 1 | Open the Streamlit dashboard (local or public URL). |
| 2 | Upload a road / traffic image (JPG, PNG, WebP, BMP) or load a built-in sample. |
| 3 | Press **Analyse image** — the SegFormer model predicts a class for every pixel. |
| 4 | View the original image and the colour-coded segmentation map side by side. |
| 5 | Adjust the opacity of the colour overlay drawn on the photograph. |
| 6 | Read the detected classes with pixel coverage, the colour legend and the processing time. |
| 7 | Download the overlay, the mask and a CSV of the detected classes. |
| 8 | *(Optional)* Upload a short road video and get a side-by-side animated preview. |

The model, mask generation, overlay rendering and statistics are all real — nothing is
mocked or hard-coded.

---

## 2. Model and supported classes

**`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`**

* Architecture: SegFormer (MiT-B0 backbone), 3.7 M parameters — small and fast on CPU.
* Trained on **Cityscapes**, the standard urban-driving segmentation benchmark.
* Input 1024 × 1024, 19 `trainId` classes.
* Weights are downloaded automatically from the Hugging Face Hub on first prediction
  (~15 MB) and cached in `~/.cache/huggingface`.

| Group | Classes |
| --- | --- |
| **Road surface** | Road, Sidewalk, **Lane marking** (derived\*) |
| **Vehicles** | Car, Truck, Bus, Train, Motorcycle, Bicycle |
| **Pedestrians** | Pedestrian, Rider |
| **Traffic controls** | Traffic sign, Traffic light, Pole |
| **Surroundings** | Sky, Building, Vegetation, Terrain, Wall, Fence |

\* Cityscapes labels the entire asphalt area as *road* and does not annotate painted lines.
The prototype therefore derives **lane markings** from the road region with an OpenCV
heuristic: pixels inside the predicted road that are locally much brighter than the asphalt
(local median contrast), low-saturation white paint or warm yellow paint, cleaned with
morphological opening and a thinness filter. This is deliberately simple and explainable
rather than a second neural network.

Every class has its own colour in `src/segmentation/classes.py`.

---

## 3. How the system works

```
upload ──► Pillow decode / EXIF fix / 1800 px cap
        ──► SegformerImageProcessor (normalise + resize to 1024×1024)
        ──► SegFormer-B0 forward pass (PyTorch, CPU)
        ──► bilinear upsample of logits ──► argmax per pixel  (19 classes)
        ──► lane-marking refinement inside the road mask      (OpenCV)
        ──► colour LUT ──► mask image + alpha-blended overlay
        ──► per-class pixel coverage, legend, processing time
```

The label map is a `uint8` array the size of the original image; the colour map is a
256-entry RGB lookup table, so rendering is a single NumPy indexing operation.
Timing measures pre-processing, inference and refinement together.

For video, frames are **sampled** (default 4 s at 3 fps) instead of decoding every frame.
Each sampled frame is segmented at 512 × 512 for speed and composited next to its
overlay into an animated GIF that plays directly in the browser.

---

## 4. Project structure

```
road-semantic-segmentation/
├── app.py                      # Streamlit dashboard (UI, state, layout)
├── requirements.txt            # pinned dependencies
├── runtime.txt                 # Python version for Streamlit Community Cloud
├── assets/
│   ├── sample_road.jpg         # highway dashcam sample (CC BY 4.0)
│   └── sample_city.jpg         # city street sample (CC0)
├── src/
│   └── segmentation/
│       ├── classes.py          # 19 Cityscapes classes + lane marking, colours, groups
│       ├── engine.py           # model loading, inference, timing
│       ├── lane.py             # lane-marking extraction (OpenCV)
│       ├── visualize.py        # colour map, overlay, statistics, legend markup
│       └── video.py            # frame sampling + GIF compositing
├── scripts/
│   └── download_model.py       # optional: pre-download the weights
└── .streamlit/config.toml      # dark theme + 100 MB upload limit
```

---

## 5. Run locally

Requires Python 3.9 – 3.12.

```bash
git clone https://github.com/<your-user>/road-semantic-segmentation.git
cd road-semantic-segmentation

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Open <http://localhost:8501>. The first prediction downloads the model weights
(~15 MB, once). To download them before your demo:

```bash
python scripts/download_model.py
```

A CPU is enough; no GPU, account or API key is required.

---

## 6. Deploy publicly

### Streamlit Community Cloud (free)

1. Push this repository to GitHub (it already contains `requirements.txt` and `runtime.txt`).
2. Go to <https://share.streamlit.io> → **Create app** → **Deploy a public app from GitHub**.
3. Repository: this repo · Branch: `main` · Main file path: `app.py`.
4. Click **Deploy**. The first build installs PyTorch (a few minutes), then the app is public.

### Hugging Face Spaces (free)

1. Create a new Space → SDK: **Streamlit** → blank template.
2. Upload this repository's files (or connect the GitHub repo).
3. In the Space's `README.md`, add this metadata at the very top and restart the Space:

```yaml
---
title: Road Semantic Segmentation
emoji: 🛣️
colorFrom: indigo
colorTo: blue
sdk: streamlit
sdk_version: 1.42.2
app_file: app.py
pinned: false
---
```

Both platforms run the same `app.py`; no code changes are needed.

---

## 7. Demo checklist for a project review

1. Load the **Highway dashcam** sample → point out road, lane dashes, sidewalk, sky, car, sign.
2. Load the **City street** sample → point out the bus, cars, pedestrian, sidewalk, buildings.
3. Move the overlay-strength slider to compare mask vs. photograph.
4. Point at **Processing time**, **Classes detected** and the coverage table.
5. Upload your own photo (a phone photo of a road works too).
6. Optional: run the video tab with a short dashcam clip.

---

## 8. Limitations

* The model is trained on **Cityscapes (German urban driving)**. Heavy rain, night-time,
  snow, very wide-angle or off-road scenes reduce accuracy.
* SegFormer-B0 is chosen for CPU speed; a larger backbone (B3/B5) or DeepLabV3+ would be
  more accurate but much slower on free hosting.
* Lane markings are a colour/contrast heuristic inside the road mask — painted arrows and
  bright road text may also be highlighted, and worn paint can be missed.
* Video output is a sampled GIF (not full-frame-rate MP4) to stay fast and dependency-light.

---

## 9. Credits and licences

* **Model:** [`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024)
  (SegFormer by Xie et al., trained on Cityscapes). The model card declares licence
  **"other"** — review the NVIDIA/SegFormer terms before commercial use; this project uses it
  for research and education.
* **Dataset:** [Cityscapes](https://www.cityscapes-dataset.com/), used only for the pretrained weights.
* `assets/sample_road.jpg` — *"WB US 441 I75 South Tampa North Lake City, Alachua dashcam"*
  by **Michael Rivera**, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:WB_US_441_I75_South_Tampa_North_Lake_City,_Alachua_dashcam.jpg),
  licensed **CC BY 4.0**.
* `assets/sample_city.jpg` — *"Roadway and bus-lane layout at Place de l'Église, Ivry-sur-Seine"*
  by **Wilfredo Rodríguez (Wilfredor)**, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Roadway_and_bus-lane_layout_at_Place_de_l%27%C3%89glise,_Ivry-sur-Seine.jpg),
  released **CC0**.
* Application code: MIT (see `LICENSE`).
