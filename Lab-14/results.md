# Multi-Scale Ulcer Localization and Detection Under Specular Reflections
### Computer Vision — Final Lab Assessment: Results Report

**Dataset:** Foot Ulcer Detection (Roboflow Universe, CC BY 4.0), YOLOv8 export, single class `ulcer`
**Splits:** train 540 images / 620 boxes · val 130 / 148 · test 71 / 84
**Hardware:** Google Colab, NVIDIA Tesla T4 · input size 640 · 40 epochs per deep model
**Evaluation:** all three paradigms scored with the same `pycocotools` COCOeval on the same 71 test images. FP/image is measured at the operating threshold (YOLO/RT-DETR conf ≥ 0.25, SVM margin ≥ 0) with IoU ≥ 0.5 matching.

---

## 1. Dataset Characteristics (Trap Analysis)

| Split | Images | Boxes | Boxes / img | Imgs with ≥2 ulcers | Small (<32²) | Medium | Large (>96²) | Imgs with glare |
|---|---|---|---|---|---|---|---|---|
| Train | 540 | 620 | 1.15 | 63 | 0.0 % | 18.9 % | 81.1 % | 54.3 % |
| Val | 130 | 148 | 1.14 | 13 | 0.0 % | 23.6 % | 76.4 % | 63.8 % |
| Test | 71 | 84 | 1.18 | 10 | 0.0 % | 15.5 % | 84.5 % | 54.9 % |

- **Specular glare** is present in more than half of the images. Glare is defined as HSV V ≥ 230 and S ≤ 40, cleaned with morphological opening.
- **Clustered lesions** appear in about 12 % of images.
- **Tiny-ulcer trap:** this dataset contains no annotations smaller than 32×32 px, so COCO **AP_small is undefined (−1)**. **AP_medium (32²–96²) is reported as the smallest-scale proxy.**

---

## 2. Quantitative Benchmark Summary (Test Set)

| Detector Paradigm | mAP@0.50 | mAP@0.50:0.95 | AP_small* | False Positives / Image | Inference Speed (FPS) |
|---|---|---|---|---|---|
| Classical ML (Sliding Window + HOG/LBP/Color + SVM, after HNM) | 0.030 | 0.006 | N/A (AP_med 0.000) | 88.18 | 0.69 (CPU) |
| Deep CNN Detector (YOLOv8s, FPN/PAN) | **0.605** | 0.374 | N/A (AP_med 0.126) | **0.17** | **74.8** |
| Vision Transformer Detector (RT-DETR-L) | 0.586 | **0.381** | N/A (AP_med **0.132**) | 0.24 | 20.3 |

\*No ground-truth box in the test split is smaller than 32×32 px, so AP_small is undefined; AP_medium is shown instead. FPS is end-to-end per image (read + pre-process + inference + post-process). Deep models ran on the T4 GPU and the sliding window on the CPU.

**Additional metrics**

| Model | AP_large | AR@100 | Precision @ op. thr. | Recall @ op. thr. | Glare FP / img | Train time |
|---|---|---|---|---|---|---|
| Classical (after HNM) | 0.007 | 0.163 | 0.009 | 0.655 | 7.32 | 9 min (CPU) |
| YOLOv8s | 0.421 | 0.474 | 0.793 | 0.548 | 0.014 | 7.8 min |
| RT-DETR-L | 0.431 | 0.512 | 0.742 | 0.583 | 0.014 | 32.0 min |

**Key takeaways**
- Both deep detectors outperform the classical pipeline by about 20× in mAP@0.50 and produce more than 350× fewer false positives.
- YOLOv8s gives the best mAP@0.50, the fewest FPs, and is 3.7× faster than RT-DETR.
- RT-DETR-L gives the best localization quality (mAP@0.50:0.95, AP_large, AP_medium) and the highest recall. That fits its NMS-free set prediction, which is better suited to clustered lesions.

---

## 3. Stage 1 — Classical Detector: Glare FPs and Hard Negative Mining

**Pipeline**
- Patches: 64×64 windows described by HOG (1764-D), uniform LBP (10-D) and an HSV colour histogram (32-D).
- Classifier: linear SVM.
- Detection: an image pyramid with effective window sizes {48, 64, 96, 128, 176} px, stride 16, then greedy NMS at IoU 0.5.
- Training patches: 1240 positives (GT crops plus flips), 2160 healthy-tissue negatives and 590 specular-glare negatives.

| Metric (test, SVM margin ≥ 0) | Before HNM | After 1 round HNM | Change |
|---|---|---|---|
| mAP@0.50 | 0.040 | 0.030 | −0.010 |
| mAP@0.50:0.95 | 0.010 | 0.006 | −0.004 |
| True Positives | 56 | 55 | −1 |
| **False Positives (total)** | 6486 | 6261 | **−225 (−3.5 %)** |
| **Precision** | 0.86 % | 0.87 % | +0.01 pp |
| Recall | 66.7 % | 65.5 % | −1.2 pp |
| **Glare-induced FPs (exact count)** | **449** (6.32 / img) | **520** (7.32 / img) | +71 |
| Share of FPs caused by glare | 6.9 % | 8.3 % | +1.4 pp |

*Hard negatives:* 6000 false-positive windows (SVM score > 0, IoU < 0.3 with any GT) mined from 200 training images and added to the negative set before retraining.

**Interpretation**
- One round of hard negative mining removed 225 false positives and nudged precision up slightly. However, it did not fix the detector, and the number of glare FPs actually **rose** (449 → 520).
- Most mined negatives were healthy skin texture next to ulcers. Retraining on them moved the linear SVM boundary away from skin texture, not away from the bright, low-saturation glare pattern.
- A linear HOG/LBP model does not have the capacity to separate glare, pale ulcer boundaries and healthy skin. Its precision stays below 1 %. Glare FPs are visible as magenta boxes in the qualitative figure.

---

## 4. Stages 2 and 3 — Convergence and Regression Stability (CNN vs Transformer)

![Training curves](figures/training_curves.png)
![Convergence](figures/convergence_comparison.png)

| | YOLOv8s | RT-DETR-L |
|---|---|---|
| Best val mAP@0.50:0.95 | 0.321 (epoch 40) | 0.358 (epoch 39) |
| Epoch reaching 90 % of best | 27 | **21** |
| Box loss used | CIoU + DFL (`val/box_loss` 1.69) | GIoU + L1 (`val/giou_loss` 0.60) |
| Val box-loss CV, last 5 epochs | **0.8 %** | 1.4 % |

- **Convergence:** RT-DETR reached a higher mAP earlier, at about epoch 21. YOLOv8 had a cold start, with mAP near 0 for epochs 2–7. Its classification-loss spikes of about 1000 at epochs 3 and 6 show early instability before the mosaic-augmented training settled. RT-DETR is not slow to converge the way the original DETR is, thanks to COCO-pretrained weights, IoU-aware query selection and its hybrid encoder.
- **Box-regression stability:** YOLOv8's box loss decreases smoothly and is the most stable at the end (CV 0.8 %). RT-DETR's validation GIoU/L1 loss is noisier, with several epochs logged as NaN (gaps in the plot). That is typical of Hungarian-matched set losses early in training, because the query–target assignment changes from epoch to epoch.
- **Augmentation:** multi-scale training used mosaic (1.0), scale jitter (±50 %) and horizontal flip, with mosaic switched off for the final 5 epochs. Copy-paste (0.3) was enabled but has no effect, because these labels are boxes only, with no segmentation masks.

---

## 5. Qualitative Failure Analysis

![Side-by-side comparison](figures/qualitative_comparison.png)

*Columns: Ground truth | Classical (after HNM) | YOLOv8s | RT-DETR-L. Box colours: green = GT, cyan = TP, red = FP, magenta = glare-induced FP.*

| Image | Challenge | Classical | YOLOv8s | RT-DETR-L |
|---|---|---|---|---|
| image113 (3 GT) | Clustered, faint lesions | Floods the image with overlapping FPs | Misses all 3 | Misses all 3 |
| image117 (3 GT) | Clustered/adjacent ulcers | Dozens of FPs, including glare FPs | 2 / 3; misses the small lower lesion | **3 / 3** |
| image126 (×2)† | Heavy specular glare | Many glare FPs on the moist wound and background | Correct, 0 FP | Correct, 0 FP |

† The test split contains two Roboflow copies of image126. This is a dataset duplicate, not an error in the pipeline.

**Observations**
- The CNN and transformer detectors both suppress glare well, with only 1 glare FP each across the whole test set.
- In clustered scenes, RT-DETR recovered the small adjacent lesion that YOLOv8 dropped. This is consistent with the NMS dilemma discussed in Q1.

---

## 6. Stage 4 — Handwritten IoU / GIoU / NMS Verification

**Source:** test image `image236`, YOLOv8 raw predictions (NMS disabled), pixel coordinates `(x1, y1, x2, y2)`.

| Box | Coordinates | Score |
|---|---|---|
| B1 | (161, 231, 375, 429) | 0.929 |
| B2 | (163, 225, 383, 432) | 0.872 |
| B_gt | (159, 226, 378, 433) | — |

![Stage 4 boxes](figures/stage4_boxes.png)

### (1) IoU and GIoU between B1 and B_gt

1. **Intersection box:**
   - x_A = max(161, 159) = 161, y_A = max(231, 226) = 231
   - x_B = min(375, 378) = 375, y_B = min(429, 433) = 429
   - Width = 375 − 161 = **214**, height = 429 − 231 = **198**
   - **I = 214 × 198 = 42 372**
2. **Areas:**
   - A(B1) = (375 − 161)(429 − 231) = 214 × 198 = **42 372**
   - A(B_gt) = (378 − 159)(433 − 226) = 219 × 207 = **45 333**
3. **Union:** U = 42 372 + 45 333 − 42 372 = **45 333**
4. **IoU** = 42 372 / 45 333 = **0.9347**
5. **Smallest enclosing box C:**
   - (min x1, min y1, max x2, max y2) = (159, 226, 378, 433)
   - Area(C) = 219 × 207 = **45 333**
6. **GIoU** = IoU − (C − U) / C = 0.9347 − (45 333 − 45 333) / 45 333 = **0.9347**

> B1 lies entirely inside B_gt, so the enclosing box equals B_gt, the penalty term is 0, and **GIoU = IoU**.

### (2) NMS with IoU threshold = 0.50

1. Sort by score: B1 (0.929) > B2 (0.872), so **keep B1**.
2. IoU(B1, B2):
   - Intersection: x 163 → 375 = 212, y 231 → 429 = 198, so I = 212 × 198 = **41 976**
   - A(B2) = (383 − 163)(432 − 225) = 220 × 207 = **45 540**
   - U = 42 372 + 45 540 − 41 976 = **45 936**
   - IoU = 41 976 / 45 936 = **0.9138**
3. 0.9138 > 0.50, so **B2 is suppressed. B1 survives.**

### Verification against code output

| Quantity | Hand calculation | Code (own NumPy) | Code (torchvision) |
|---|---|---|---|
| IoU(B1, B_gt) | 0.9347 | 0.93468 | 0.93468 |
| GIoU(B1, B_gt) | 0.9347 | 0.93468 | 0.93468 |
| IoU(B1, B2) | 0.9138 | 0.91379 | — |
| NMS keep (index) | B1 only | `[0]` | `[0]` |

All three agree.

> **Note:** B2 localizes the ulcer better (IoU with GT = 0.9508 vs 0.9347), yet NMS keeps B1 because it ranks by classification score, not localization quality. This is a known weakness that IoU-aware scoring addresses.

---

## 7. Analytical Assessment Questions

### Q1. The NMS Dilemma in Clustered Ulcers

**Why NMS discards true lesions:**
- NMS keeps the highest-scoring box and deletes every other box whose IoU with it is above 0.5, assuming they are duplicates of the same object.
- When two small ulcers touch, their correct boxes can overlap with IoU > 0.5, so the second ulcer is removed as a "duplicate" and becomes a false negative.
- A fixed threshold cannot fix this. Raising it lets real duplicates through; lowering it deletes even more adjacent lesions.
- The model never learned to separate them, because NMS is a hand-crafted post-processing step outside training.

**How Hungarian matching in DETR / RT-DETR removes the bottleneck:**
- **During training,** each ground-truth ulcer is matched one-to-one with exactly one object query, using a combined class + L1 + GIoU cost. Unmatched queries are trained to predict "no object".
- The network therefore learns to output **exactly one box per ulcer**. Self-attention between queries lets them "communicate", so two queries do not claim the same lesion.
- **At inference** no NMS is needed: adjacent or overlapping ulcers are kept as separate predictions.
- In our results, RT-DETR detected all 3 clustered ulcers in image117, while YOLOv8 missed the small adjacent one.

### Q2. Image Pyramids vs Feature Pyramid Networks (FPN)

**Image pyramid (classical):**
- **Cost:** the image is resized to *S* scales, and features plus the classifier are recomputed for every window at every scale. Cost grows roughly as O(S × windows × descriptor), and our detector ran at only 0.7 FPS.
- **Tiny ulcers:** upsampling a lesion smaller than 32×32 adds no information, only blur. Handcrafted HOG/LBP features on so few pixels have weak semantics, so they cannot be told apart from glare or skin texture.

**FPN (modern CNN):**
- **Cost:** the backbone runs once. A top-down pathway with lateral 1×1 connections adds deep, semantically strong features to the high-resolution shallow maps (strides 8, 16, 32) at small extra cost, so it runs in real time (75 FPS).
- **Tiny ulcers:** they are detected on the high-resolution P3 level (stride 8), which has both **fine spatial detail and high-level semantics**, so they do not vanish after deep downsampling.

**Conclusion:** FPN is far cheaper and keeps much more semantic detail for tiny ulcers.

### Q3. Clinical Risk Trade-Offs (FP vs FN)

A missed early or malignant ulcer (FN) is clinically worse than a false alarm (FP), so the system should be tuned for **high sensitivity with a bounded FP rate**:

- **Confidence threshold:** choose it on the validation set from the PR curve, to meet a target recall (e.g. ≥ 95 %) rather than maximum F1. In practice that means a lowish threshold, about 0.15–0.25.
  - Cap the alert load with a maximum FP/image (our deep models run at only 0.17–0.24 FP/image at 0.25).
  - Use two tiers: *high-confidence = alert*, *low-confidence = flag for review*.
- **Focal loss:**
  - Down-weights the many easy background boxes, so training concentrates on hard cases: tiny or faint ulcers and glare look-alikes.
  - Increase α for the ulcer class and γ (≈ 2) so that misses cost more.
- **CIoU loss:**
  - Penalizes overlap, centre distance and aspect-ratio mismatch, giving tighter, more stable boxes.
  - Better localization means fewer offset or duplicate FPs and more TPs clearing the IoU ≥ 0.5 match.
- **Reducing glare FPs without losing recall:**
  - Hard-negative mining of glare patches.
  - Glare inpainting or polarization during pre-processing.
  - Temporal or multi-frame confirmation in endoscopy video.
  - Final review of low-confidence flags by a clinician.

---

## 8. Limitations

- The dataset has **no ulcers smaller than 32 px**, so the tiny-ulcer trap could not be evaluated directly (AP_small undefined).
- The test set is small (71 images, 84 boxes) and contains duplicate Roboflow exports, so metric variance is high.
- Training used 40 epochs; both deep models were still improving at the end (best epochs 39–40), so longer training would likely raise mAP.
- The classical detector uses square windows only and a linear SVM. Aspect-ratio windows or a kernel SVM would help, but would not close the gap to the deep detectors.
