# Paper Review: AdvTiles — learnable-tile camouflage clothing rendered with 3D Gaussian Splatting; reports YOLO26 and YOLOv8 numbers

## Citation
- Jinlei Wang, Jiahuan Long, Mingkai Sun, Yafei Guo, Yuanhao Huang, Ming Wang, Junqi Wu, Jiacheng Hou, Hongbo Chen, Xingxing Wei, Tingsong Jiang, Wen Yao. "AdvTiles: Physical Adversarial Camouflage Clothing against Person Detectors via Learnable Tiles." arXiv:2608.06801v1, 7 Aug 2026. Affiliations: Sun Yat-sen U., Chinese Academy of Military Science, Shenzhen U., SJTU, Beihang. Venue: preprint (AAAI-style format, no venue stated).
- Local PDF (2026-08-14) is byte-identical in text to arXiv v1 (same 58,796-char extraction). Title and ID verified.
- Code: **none released / no URL in the paper.**

## Problem
Patches cover too little of the body and fail when the viewpoint changes. Full-body adversarial textures work from more angles but look conspicuous. The natural camouflage approach (AdvCaT, Voronoi control points) optimizes the texture globally, which leaves little local control. AdvTiles wants natural-looking camouflage clothing that still hides a person from 360° and at a range of distances.

## Method
- **Texture parameterization**: a small colour palette C, and N=76 learnable 64×64 "tiles" with edge keys (Wang-tile style) so neighbours join seamlessly. Each tile has learnable translation, boundary sharpness, contour frequency and region-size parameters (Eq. 3, Fig. 3a).
- **Layout**: logits Z over (tile × grid cell). A **straight-through Gumbel-Softmax** picks one tile per cell (hard forward pass, soft gradients, temperature annealed). Tile appearance and layout are optimized jointly (Eq. 4–5).
- **Rendering/EOT**: the UV texture is mapped onto the T-shirt and trouser Gaussians of a **3D Gaussian Splatting human model** (geometry frozen). The model is rendered at sampled viewpoints and scales, relit with HDR environment maps, and composited onto nuScenes backgrounds. The backgrounds are pre-augmented with IC-Light into sun/rain/dusk/night variants. All steps are differentiable.
- **Loss (Eq. 11)**: L = 1.0·L_det + 0.5·L_edge + 0.5·L_div + 0.3·L_seam.
  - L_det = person confidence of the box with the highest IoU to the GT person box (Eq. 7). It is a targeted max-IoU-box loss, not max-over-all-boxes.
  - L_div = negative entropy of tile usage. L_edge = soft edge-compatibility. L_seam = L1 colour continuity across tile borders (a TV-like smoothness term restricted to seams).
  - No NPS term. The fixed palette plays that role.
- **Optimizer/budget**: AdamW, 800 epochs, batch 32, images 416×416, clothing Gaussian scale 0.3. About 71.5 s/epoch at the default tile size (Fig. 6), so **~16 GPU-hours** per texture (my arithmetic: 800×71.5 s). GPU model not stated.

## Experimental Setup
- Data: 912 nuScenes backgrounds × 4 IC-Light conditions = 3,648 composites (2,432 train / 1,216 test). **The test set is synthetic 3DGS renders, not real photos.**
- Victims (10): YOLOv5, **YOLOv8**, YOLOv13, **YOLO26** (Ultralytics, cited as arXiv:2606.03748), RetinaNet, FCOS, SSD, Faster R-CNN, Deformable-DETR, Conditional-DETR. **Model sizes (n/s/m) are not stated.** The confidence threshold and exact ASR definition are only "following AdvReal".
- Baselines: AdvPatch, NatPatch, T-SEA, AdvReal (patches) plus tiled "-T" variants. AdvTexture, AdvCaT (textures). RandCam.
- Physical: printed T-shirt and trousers, indoor/outdoor, 360° (Fig. 7–8), compared against AdvCaT and ordinary camouflage.

## Results
Table 1 (YOLOv5 white-box, digital; reconstructed from column order in the PDF):
| Method | ASR↑ | Recall↓ | F1↓ |
|---|---|---|---|
| AdvPatch | 12.6 | 87.4 | 92.4 |
| AdvPatch-T (tiled) | 62.1 | 37.9 | 54.3 |
| T-SEA-T | 94.6 | 5.4 | 9.2 |
| AdvReal-T | 97.2 | 2.8 | 4.2 |
| AdvCaT | 73.6 | 26.4 | 41.2 |
| **AdvTiles** | **97.5** | **2.5** | **4.5** |

Figure 5 transfer matrix (ASR %, rows = surrogate, diagonal = white-box; "Avg" = mean of the 9 black-box columns, which I checked by arithmetic). **YOLO-family excerpt:**
| Train → test | v5 | v8 | v13 | YOLO26 | FCOS | Faster R-CNN | BB Avg |
|---|---|---|---|---|---|---|---|
| YOLOv5 | **97.5** | 54.1 | 63.4 | 63.9 | 99.3 | 4.3 | 56.4 |
| YOLOv8 | 75.8 | **81.8** | 45.0 | 63.2 | 97.2 | 12.1 | 57.5 |
| YOLOv13 | 89.8 | 52.8 | **93.7** | 71.9 | 98.7 | 32.7 | 62.2 |
| **YOLO26** | 90.7 | 80.1 | 66.0 | **90.0** | 100.0 | 33.5 | 69.3 |
| Faster R-CNN | 75.5 | 55.8 | 56.5 | 57.4 | 99.3 | **98.9** | 75.5 |
- **YOLO26 findings**: white-box ASR 90.0%. A YOLO26-trained texture is also the best YOLO-family transfer source (BB avg 69.3%; 80.1% on YOLOv8). Transfer *into* YOLO26 from other surrogates is 40.5–71.9% (lowest from Conditional-DETR at 40.5 and FCOS at 46.1; highest from v13 at 71.9).
- YOLOv8 is the hardest YOLO in white-box (81.8%). The "86.2% average ASR" headline is the mean of the 10 white-box diagonals (I checked this).
- FCOS is fooled almost universally (97–100% from every surrogate), which suggests FCOS is fragile rather than that the texture is universal.
- Table 2 (digital, YOLOv5): ASR 95.9% at 3 m → 60.8% at 9 m; ≥95.2% across horizontal angles 0–270°; 88.9% at a 30° vertical angle. AdvCaT is 15–77% on the same splits.
- Physical (Fig. 8): ">90% at most viewing angles" over 360°. This comes from a plot; there is no numeric table, the number of frames isn't given, and I can't tell which detector it is (presumably YOLOv5).
- Ablation (Fig. 6): 64×64 tiles is best (~93.8% ASR, 71.5 s/epoch). Gains plateau at 76 tiles (~91.5%).

## Defense Evaluation
- **None.** It is not tested against any patch/texture defense (no SAC, inpainting, purification, adversarial training, or detection). Because the attack covers the whole garment rather than a localized patch, localized-patch defenses (ObjectSeeker, PatchZero/SAC masking, inpainting patch-recover) face an out-of-model threat.

## Cost
- Training: about 16 h of GPU per texture, plus building a 3DGS human avatar with UV-mapped clothing, HDR maps, and IC-Light background generation (another diffusion model). It's a heavy pipeline. Evaluation: re-rendering, or simply using photos.
- Not reproducible today without code.

## Relevance to the Project
- This is the **only paper in this batch with YOLO26 numbers**, and it shows YOLO26 is *not* inherently robust to a full-body texture: 90% white-box, 63–72% from YOLO surrogates. That contrasts with our patch result (16% suppression on YOLO26n), which suggests coverage area and EOT are the gap rather than the YOLO26 architecture alone. Caveats: synthetic renders, unknown model size, and an unspecified conf threshold.
- YOLOv8 numbers (81.8% white-box) support "texture beats patch" for our main target.
- It's an out-of-scope threat for patch-localization defenses. Bad Triangle should mark full-body textures as a separate threat class.

## What This Means for Bad Triangle
- **Training recipe ideas (not a direct plugin)**: (1) the max-IoU-box person loss; (2) a fixed colour palette with tile/Gumbel layout as a printable, natural parameterization; (3) a seam/TV loss; (4) aggressive background-condition EOT (weather/night relighting); (5) training on YOLO26 transfers best to other YOLOs.
- A cheap 2D approximation is feasible: a tiled "texture patch" covering the torso/legs of COCO persons, with TPS warp, colour/lighting EOT, and the max-IoU loss. Effort **M** on Colab. The full 3DGS pipeline is **L** and needs code that doesn't exist publicly.
- Evaluation: our 2D defenses should report the case where "adversarial region > ~25–50% of the person box", since localized-patch assumptions break there.
- CPU: no for training. Evaluation of a fixed texture is OK on CPU.

## Open Questions
- Which YOLO26 and YOLOv8 sizes? What conf threshold and ASR definition? Is the GT person count matched?
- Do the results hold on real COCO/INRIA photos rather than its own renders? Is there a physical YOLO26 result?
- How would ObjectSeeker, adversarial fine-tuning, or diffusion purification fare against full-body camouflage?
- Code release?

## Evidence Confidence
pdf_verified (full arXiv v1 / local PDF read; Table 1 and Figure 5 values reconstructed from the extracted text and cross-checked against the diagonals and the 86.2% average). Read 2026-11-21.
