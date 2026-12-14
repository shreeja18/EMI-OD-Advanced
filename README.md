# EMI-OD Advanced
## Entropy and Mutual Information Driven Enhanced Object Detection for Sports

Research + engineering starter project for uncertainty-aware sports object detection.

### Research objective
Study whether ensemble disagreement and test-time augmentation stability can identify
fragile detections in sports footage, and whether uncertainty-aware review/filtering
improves the reliability/efficiency trade-off compared with confidence-only filtering.

### Hardware plan
- Local Windows laptop (Intel i7-13620H, 16 GB RAM, Intel UHD): coding, CPU inference,
  data preparation, visual inspection and lightweight experiments.
- Google Colab GPU: model training/fine-tuning, ensemble inference and larger evaluation.
- Do not expect CUDA acceleration on the listed Intel UHD graphics.

### Scope
Initial classes should be selected based on the dataset actually obtained, for example:
`player`, `ball`, `racket`, `shuttlecock`, `goalkeeper`, `referee`.
Do not assume every dataset contains every class. Dataset labels and license must be checked.

### Setup (Windows)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For local CPU use:
```powershell
python main.py --source data/images --weights yolov8n.pt --device cpu
```

For Google Colab, install dependencies in a GPU runtime:
```bash
pip install -r requirements-colab.txt
```

### Run a single detector
```bash
python main.py --source data/images --weights yolov8n.pt --device cpu
```

### Run a detector ensemble
Use at least two independently trained or differently configured checkpoints:
```bash
python main.py --source data/images --weights yolov8n.pt yolov8s.pt --device cpu
```
The first checkpoint is the reference detector whose boxes are enriched with ensemble
uncertainty scores. The other models provide comparison predictions. For a stronger
study, train separate checkpoints on the same sports dataset using different seeds,
augmentations or architectures.

### Run tests
```bash
pytest -q
```

### Metrics and interpretation
For each reference detection, the system computes:
- predictive entropy over an approximate categorical distribution;
- ensemble disagreement score (entropy of the ensemble mean minus mean member entropy);
- horizontal-flip match stability;
- confidence and IoU association diagnostics.

**Scientific qualification:** YOLO's standard `Results` API exposes the top predicted
class and confidence, not a calibrated full class posterior. This starter therefore
constructs a transparent confidence/background proxy distribution. Its MI-style
quantity is an ensemble disagreement proxy, not a fully Bayesian posterior MI.
Do not describe it as calibrated epistemic uncertainty. For publication-grade work,
extract calibrated class distributions from model logits or implement a probabilistic
detector and validate calibration.

### Research protocol
1. Freeze dataset version, class map, train/validation/test split and license.
2. Train or select a baseline detector. Keep the test split untouched.
3. Evaluate baseline precision, recall, mAP50, mAP50-95 and latency.
4. Run ensemble and augmentation uncertainty scoring on the same test images.
5. Compare confidence-only ranking with uncertainty-aware review at matched detection
   budgets or matched recall.
6. Report bootstrap confidence intervals where feasible.
7. Include failure cases: tiny/fast ball, motion blur, occlusion, lighting, crowded frames.
8. Report measured results only. Never invent accuracy or claim improvement without
   a held-out labelled evaluation.

### Dataset strategy
Start with a small, legally usable sports detection dataset with bounding-box labels.
A good first experiment is one sport and a small, well-defined class set. Use Roboflow
Universe, Kaggle or an official research dataset only after checking its exact license,
label schema and redistribution terms. Keep source URLs and license notes in
`docs/dataset_card.md`.

### Suggested research experiments
- E1: Baseline YOLO confidence threshold sweep.
- E2: Single-model horizontal-flip stability.
- E3: Two- or three-model ensemble disagreement.
- E4: Compare confidence-only vs uncertainty-aware review at the same review budget.
- E5: Stratify by object size, occlusion, blur and class.
- E6: Compare inference latency and memory cost.

### Planned extensions
- Calibrated logits/probabilities and proper predictive mutual information.
- Deep ensembles trained with independent seeds.
- ByteTrack/BoT-SORT tracking for temporal consistency.
- Small-object detection improvements for shuttlecock/ball.
- Streamlit demo with video upload and uncertainty overlays.

### Resume bullets (use only after implementation and measurement)
**EMI-OD — Uncertainty-Aware Sports Object Detection**
- Developed a YOLO-based sports detection pipeline with ensemble inference and
  test-time augmentation to assess prediction stability.
- Implemented Shannon predictive entropy and an ensemble disagreement metric using
  IoU-based cross-model detection association.
- Built confidence-based and uncertainty-aware detection review workflows and
  evaluated them using mAP, precision, recall, stability and inference latency.

Add the actual sport, dataset, model details and measured results after experiments.
