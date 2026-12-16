# Paper Review: UAV Model-Agnostic Patch Removal — a 1.2M-param Attention-UNet trained on DTD-texture occlusions "inpaints away" patches before any detector

## Citation
- Title: Model Agnostic Defense against Adversarial Patch Attacks on Object Detection in Unmanned Aerial Vehicles
- Authors: Saurabh Pathak, Samridha Shrestha, Abdelrahman AlMahmoud (Secure Systems Research Center, TII, Abu Dhabi)
- Venue/year: arXiv 2405.19179 (v1 2024; v2 24 Sep 2025 read). Conference venue not stated in the PDF.
- Code: none found (no link in the paper).

## Problem
- Threat model (Sec. III-B): white-box attacker with the deployed detector and training data; goal is to hide vehicles (vanishing attack). Patch is placed ON the object, 64x64 base patch scaled to 15-35% of box area during training, fixed 20% of box area at eval. Thys et al.-style loss: NPS + TV + class score; EOT transforms (flip, hue ±0.08, contrast/saturation 0.5-1.5, brightness ±0.3, noise ±0.1, rotation ±20°).
- Detectors (Table I): ResNet50v2-SSD, ResNet50v2-RetinaNet, DenseNet121-RetinaNet, EfficientDet-D3, EfficientDet-Lite4, YOLOv5-Small, YOLOv5-Medium; all modified to drop the top FPN level and add a high-res level. 4 vehicle classes (Car/Van/Bus/Truck) on VisDrone, 640x640 input. Objects <0.1% of image area removed (~90% of images kept).
- Defense assumption: the patch sits on the object and partially occludes it. Defense never sees adversarial patches or the detector during training.

## Method
- Frame patch defense as occlusion removal / image restoration. Pre-processing autoencoder outputs a "cleaned" full image that feeds any detector unchanged.
- Architecture (Sec. IV-B): Attention U-Net, encoder = ImageNet-pretrained EfficientNet-B0 (top-level feature map dropped, extra high-res map added), slim decoder with one conv per level, 5 levels with 16/32/64/128/256 filters, multiplicative attention gates, no pooling, Hard-Swish activations. ~1.2M parameters.
- Training data (Sec. IV-A, Eq. 1-3): take clean VisDrone image x, paste random Describable Textures Dataset (DTD) textures as patches inside each ground-truth vehicle box with the same transform set as the attack (Eq. 1 T(p,y), Eq. 2 placement A(...)), and train to reconstruct the clean x with pixel MSE (Eq. 3). Inputs in [-1,1].
- Key idea: adversarial patches look like textures, so learning to remove arbitrary textures on objects generalises to adversarial patches without attack knowledge.
- Optim: 200 epochs, batch 16, SGD+momentum, cosine LR; backbone not frozen.
- Reimplementation for us: same recipe on COCO person boxes with DTD textures at 15-35% of box area; MSE to clean image. Straightforward.

## Experimental Setup
- VisDrone test set; AP and AR at IoU 0.5; ASR = fraction of correctly detected objects lost after patching, averaged over recall thresholds and classes. Mean of 5 runs.
- Baselines: gray patch, random patch (occlusion controls); a model-agnostic segmentation-masking baseline (same Attention-UNet trained to segment the DTD patch, mask inverted and multiplied into the image) (Sec. V-A, Fig. 6).
- Physical: toy 1:50 cars, 1-6 ft heights, ~100 images, YOLOv5s fine-tuned from VisDrone, printed patch (Sec. V-B, Fig. 7) — qualitative only.

## Results
| Setting | Number | Source |
|---|---|---|
| Clean AP50 range across 7 detectors | 0.54-0.61 | Table I |
| Adv-patch ASR, no defense (mean all models) | 84% (per model 72-92%) | Table I, Sec. III-C |
| Gray / random patch ASR, no defense | 53% / 55% mean | Sec. III-C |
| YOLOv5s: AP clean -> adv | 0.58 -> 0.20, ASR 0.85 | Table I |
| YOLOv5m: AP clean -> adv | 0.61 -> 0.11, ASR 0.88 | Table I |
| Adv ASR with defense (mean) | 84% -> 59% (~30% relative) | Sec. V-A, Fig. 5 |
| Gray / random patch ASR with defense | ~13% / ~21% relative improvement | Sec. V-A |
| Segmentation-masking baseline | "insufficient" — shown only in Fig. 6, no numbers in text | Fig. 6 |
| Inference overhead | ~4% added per-image pipeline time (unoptimised) | Sec. V-A RQ2 |
| Clean-image AP after defense | not reported | — |

- Note: 59% residual ASR is still high; the defense only partly helps. Per-model defended numbers are only in Fig. 5 (bar chart), not tabulated.

## Adaptive-Attack Evaluation
- No. Patches are optimised against the bare detector, then the autoencoder is applied. No BPDA/EOT through the autoencoder, no attacker who knows the defense. The autoencoder is fully differentiable, so a white-box attacker could optimise through it end-to-end trivially. Authors admit (Sec. VI) that patterns outside the learned texture distribution "are likely to escape the defense."

## Cost
- 1.2M params; ~4% added time vs. the detection pipeline (hardware not stated). Training 200 epochs on VisDrone (GPU type not reported). Clean accuracy cost not reported.

## Relevance to the Project
- Very close to our blind patch-recover/inpaint plugin, but learned and single-stage (no explicit mask). Good cheap baseline: "texture-occlusion autoencoder" trained without any adversarial patches.
- Their attack is weaker than ours in one way (20% box area, aerial small objects) and the defense still leaves 59% ASR — expect similar partial recovery vs. our YOLOv8n patch.
- Useful insight: report gray/random patch controls; a big chunk of "attack" effect is occlusion alone (53-55% ASR here). We should add gray/random patch baselines to the COCO eval (our 0.736 -> 0.693 drop should be compared to a gray patch of the same size).
- Not tested on YOLOv8/11/26; YOLOv5 is the closest.

## Bad Triangle Plugin Fit
- Kind: preprocess / purifier (image -> image).
- Effort: M (train small UNet on COCO-person + DTD on Colab; inference plugin trivial).
- CPU ok: yes for inference (1.2M params, EfficientNet-B0 encoder); training on Colab.
- Needs: DTD dataset, COCO person boxes, segmentation_models_pytorch-style Attention-UNet or hand-rolled; MSE training loop. Differentiable, so adaptive attacker can go straight through (no BPDA needed) — good stress test for our adaptive harness.

## Open Questions
- Clean mAP degradation from passing every image through the autoencoder?
- How does it do when patch exceeds the 15-35% training range or sits off-object?
- Would a full-gradient adaptive attack (defense in loop) drive ASR back to ~84%+? Almost certainly — worth measuring.
- Per-model defended numbers (only plotted).

## Evidence Confidence
pdf_verified (full arXiv v2 text read), read 2026-11-21.
