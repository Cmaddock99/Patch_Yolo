# Paper Review: AdvTexture (TC-EGA): expandable adversarial cloth texture that hides people from many angles

## Citation
- Zhanhao Hu, Siyuan Huang, Xiaopei Zhu, Fuchun Sun, Bo Zhang, Xiaolin Hu. "Adversarial Texture for Fooling Person Detectors in the Physical World." CVPR 2022, pp. 13307–13316. arXiv:2203.03373 (v4, 13 Aug 2022), Tsinghua University. I checked that the arXiv ID matches the PDF title.
- Code: https://github.com/WhoTHU/Adversarial_Texture (MIT). Not linked in the PDF; I found it by web search. The repo name, authors and title all match.

## Problem
A single adversarial patch on a T-shirt only works while it faces the camera. As the person turns, the camera sees only a deformed fragment of it, which the authors call the "segment-missing problem". Tiling the same patch helps a little but is inefficient. The goal is a texture of arbitrary size where **every local crop is adversarial**, so clothing made from it works at any viewing angle.

## Method
- **Stage 1, Expandable Generative Attack (EGA).** A 7-layer fully-convolutional generator (FCN, zero padding everywhere including the latent input) maps a spatial latent z (B×128×9×9) to a 324×324 texture. The authors prove (Thm 2, Cor 2.1) that with an FCN and i.i.d. Gaussian z, every crop of a given size follows the same distribution. Training for adversarial crops therefore makes every crop of any larger texture adversarial.
- The generator is trained to approximate an energy-based "adversarial distribution" p_adv ∝ exp(−U). The objective (Thm 1, Eq. 3) is E[U] minus a Deep-InfoMax JSD mutual-information term, which keeps outputs diverse. An auxiliary network T (Fig. 4) estimates the MI.
- **Energy U (Eq. 6–8)** = (U_obj + α·U_TV)/β, where U_obj is the expected detector confidence over boxes and U_TV is total variation. **No NPS term** is mentioned.
- **EOT**: random scale, contrast, brightness and noise, plus random **TPS deformation** (as in Adversarial T-shirt). Patches are pasted at random positions inside the persons' predicted boxes on INRIA training images.
- **Stage 2, Toroidal Cropping (TC).** The generator is frozen and a small local latent (1×128×4×4) is optimized. Training latents (9×9) are cropped "on a torus", i.e. with wrap-around, so the final latent can be tiled seamlessly to any size. Adam with lr 1e-3 for stage 1 and 0.03 for stage 2.
- Pixel-space variant **TCA**: directly optimize a 300×300 wrap-around texture, taking 150×150 toroidal crops at each step. This is cheap and has no generator.
- Box filtering: target boxes come from detector predictions on training images (conf >0.5 for YOLO, >0.75 for R-CNNs, NMS 0.4).
- Compute budget and epochs: not reported in the paper.

## Experimental Setup
- Train on INRIA Person (614 train), digital test on the INRIA test set (288). The digital metric is AP with **clean-image detections (conf 0.5) as GT**, so clean AP = 1.0.
- Detectors: YOLOv2 (main), YOLOv3, Faster R-CNN, Mask R-CNN (COCO-pretrained, person class only). The physical transfer study adds RetinaNet and Cascade Mask R-CNN. There are no YOLOv5+ models.
- Physical: textures printed on polyester and tailored into T-shirts, skirts and dresses. 3 subjects turn in a full circle 2 m from the camera, indoor and outdoor, giving 192 labelled frames per garment.
- Physical metric: ASR is the fraction of frames with no box at IoU>0.5 with the GT. mASR averages ASR over confidence thresholds 0.1–0.9.

## Results
Digital, YOLOv2 (Table 1; AP, lower means a stronger attack):
| Method | AP | Expandable |
|---|---|---|
| Random texture | 0.963 | yes |
| AdvPatch (Thys) | 0.352 | no |
| AdvPatchTile | 0.827 | yes |
| AdvTshirtTile | 0.844 | yes |
| **TC-EGA** | **0.362** | yes |
| EGA / TCA / RCA2× / RCA6× | 0.470 / 0.664 / 0.606 / 0.855 | |
- Digital AP on other detectors (Table S1): YOLOv3 0.511, Faster R-CNN 0.419, Mask R-CNN 0.492.
- Physical YOLOv2 T-shirt (Fig. 10): TC-EGA AP 0.359, compared with ~0.95–1.0 for AdvPatch, AdvPatchTile, AdvTshirt and random. **The original AdvPatch gives physical AP 0.995, i.e. it is useless on a turning person.**
- Physical mASR by garment, YOLOv2 (Table 2): random 0.092, T-shirt 0.771, skirt 0.287, dress 0.893. More covered area gives a stronger attack.
- Physical mASR by detector (Table 3): YOLOv2 0.743, YOLOv3 0.701 (with input downscaled 50%, see below), Faster R-CNN 0.930, Mask R-CNN 0.855. Random is ≈0 on all of them.
- Distance (Fig. S3): mASR 0.791 at 1.6 m, falling to 0.257 at 7.0 m.
- Physical transfer (Table S3; rows = target, columns = source): YOLO-trained clothes transfer poorly to R-CNNs (0.000–0.037). R-CNN-trained clothes transfer to RetinaNet (0.90/0.84) and to YOLOv2 (0.62/0.55), but less to YOLOv3 (0.24/0.36). YOLOv2↔YOLOv3 gives 0.52–0.53.
- The YOLOv3 caveat (Supp. F) matters: the attack biases toward one FPN branch (the scale of most training boxes), so the authors rescaled test frames by 50% to bring persons into that branch's range. **A multi-scale head can be dodged simply by person scale.** This is relevant to YOLOv8 and YOLO26 heads too.

## Defense Evaluation
- None. The paper tests no defense, only mentions defenses in the impact statement, and runs no adaptive attack.

## Cost
- Stage 1 trains a small FCN plus an MI network, a GAN-scale job but small (324 px output). Stage 2 and TCA are cheap latent or pixel optimizations. No timing is given; from the architecture I'd estimate a few GPU-hours. Printing needs digital textile printing plus a tailor.

## Relevance to the Project
- This is the canonical **texture-vs-patch** result and directly explains part of our problem. Our universal patch at 25% of person height is a "segment" attack. Texture-style coverage combined with toroidal crops is the recipe for location- and angle-robust suppression.
- The models are old (YOLOv2/v3, R-CNNs). Transfer is weak across families, and YOLO-trained clothes give ≈0 on R-CNNs. Our setting needs a YOLOv8n/YOLO11n/YOLO26n retrain.
- **TCA (pixel-space toroidal cropping) is the cheap, high-value takeaway.** It is just our existing patch optimizer with wrap-around random crops, so the patch becomes tileable and crop-robust.
- It shows that INRIA-trained attacks plus clean-prediction-as-GT AP overstate strength compared with our COCO-GT AP50 protocol.

## What This Means for Bad Triangle
- **Training recipe (strongly recommended):** add a "toroidal crop" mode to our patch trainer: an L×L texture with random 0.5L wrap-around crops per step, TPS + colour/brightness/noise EOT, and TV. At eval, apply as (a) a single crop at 25% of person height, comparable to our current patch, and (b) a tiled torso region covering ~40–60% of the box. Train on COCO persons on Colab. Effort **S–M**. Training needs Colab; evaluating a fixed texture runs on CPU.
- **Attack plugin:** a "texture region" applicator (paste a tiled texture over the torso and legs mask or box sub-region). It reuses the patch-application code. Effort **S**.
- Defense angle: large-area textures break the "small localized patch" assumption of ObjectSeeker, PatchZero/SAC and inpainting recover. Bad Triangle should report defense performance vs adversarial-area fraction.
- Scale lesson: report attack and defense results binned by person size, since YOLOv3 attacks were branch-specific.

## Open Questions
- How does a TCA/TC-EGA retrain on YOLOv8n/YOLO26n behave under COCO-GT AP50?
- Does tiling defeat the inpainting patch-recover defense, which assumes one compact patch?
- Is FCN-generated texture better than TCA for modern YOLOs? TCA was much worse on YOLOv2 (0.664 vs 0.362).
- No compute or epoch figures are reported; check the repo configs.

## Evidence Confidence
pdf_verified. I read the full arXiv v4 text including supplementary Tables S1–S3. Code URL from web search. Read 2026-11-21.
