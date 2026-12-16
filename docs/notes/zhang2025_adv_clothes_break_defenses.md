# Paper Review: Adversarial Clothes vs 9 Defenses — one set of clothes breaks patch defenses physically

## Citation
- **Title:** A Single Set of Adversarial Clothes Breaks Multiple Defense Methods in the Physical World
- **Authors:** Wei Zhang, Zhanhao Hu, Xiao Li, Xiaopei Zhu, Xiaolin Hu (Tsinghua; UC Berkeley; CIBR)
- **Venue / Year:** 2025. The arXiv v1 (20 Oct 2025) carries an Elsevier template ("© 2025 Elsevier Ltd"), but the journal name is not stated, so venue = not found.
- **arXiv:** 2510.17322
- **Code:** https://github.com/weiz0823/adv-clothes-break-multiple-defenses (PyTorch 1.13, pytorch3d 0.7, mmdet 2.28, CUDA)

## Problem
- **Attack paper** that evaluates defenses. **Hiding** attack on the person class, **physical** (printed shirt + trousers) and digital (3D-rendered).
- **White-box.** "Adaptive" here means optimizing the texture through the defended model, done only for AT and FNC. There is also an ensemble attack over {undefended, AT, FNC}, and transfer to the other defenses.
- **Detectors:** Faster R-CNN and FCOS (mmdet, COCO-pretrained), inputs 416×416. **No YOLO targets** (the repo downloads YOLOv2/v3 weights but the paper evaluates only FRCNN/FCOS).
- **Core claim:** patch defenses were tuned to patch sizes. Enlarge the patch, or cover the body with texture, and they fail.

## Method
- **Patch-size motivation (§3, Fig. 1):** AdvPatch (Thys) on INRIA against FNC-defended FRCNN. Patch edge = c·(box diagonal), c0 = 0.2, relative size κ = c/c0 ∈ [1.0, 1.5]. Patch resolution is fixed at 300×300 so the attack's search space stays the same size.
- **Texture3D attack (§4.1):** the AdvCaT 3D rendering pipeline (Hu et al. 2023) *without* the camouflage generator, i.e. a pixel-wise texture map on a 3D person mesh. Adds a TV loss, EOT plus TPS deformation, and a new **position jittering** step (§4.2): optimize a padded latent texture of size (1+γ)w × (1+γ)h, take random crops each step, and use the center crop for print/eval. γ = 0.1.
- **Training:** 100 epochs, Adam, lr 0.01, 506 background images (376 train / 130 test).
- **Defenses broken (9), across four categories (§2.2):**
  - Preprocess: LGS, IDBD (entropy + gradient), Jedi (entropy + autoencoder + inpaint), SAC (U-Net segmenter), NAPGuard (patch detector).
  - Feature filter: FNC (feature-norm clipping), APE (patch-feature energy).
  - Adversarial training: AT, using Li et al. 2023a checkpoints, ℓ∞ ε = 4/255.
  - Defensive frame: UDF.
  - PAD is described but **not** evaluated.

## Experimental Setup
- **Digital:** person AP@0.5 on rendered images (Tables 1–3).
- **Physical:** ASR = % of frames with no person box at IoU > 0.5 and confidence > 0.5. 2 actors, a video of each turning in a full circle, plus distance runs from 3–8 m.
- **Attacks compared:** random texture; non-adaptive (optimized on undefended FRCNN); AT-adaptive; FNC-adaptive; Ensemble.

## Results
| Setting | Key numbers |
|---|---|
| Patch size, FNC-FRCNN (§3) | κ=1.0: AP > 53.01% vs undefended 37.30%. At κ=1.5 the adaptive patch shows no significant difference from undefended. |
| Digital, FRCNN (Table 1) | Adversarial texture AP: undefended 0.03, AT* 5.97, Jedi 5.32, FNC* 0.91, SAC 0.43, NAPGuard 0.08 (*adaptive) |
| Digital, FCOS (Table 2) | Every defense below 6.74 AP; best is UDF at 6.74 |
| Digital transfer (Table 3) | AT holds on non-adaptive (62.65) and FNC-adaptive (69.12) textures. The Ensemble texture pushes every defense to ≤ 17.24 AP (Jedi worst-case 17.24) |
| **Physical, Ensemble clothes (Table 4)** | ASR: undefended 96.09, FNC 98.44, SAC 96.09, NAPGuard 96.09, APE 94.53, Jedi 87.50, LGS 82.81, UDF 81.25, IDBD 69.53, **AT 64.84** (lowest) |
- **AT physical:** 5.47% ASR on non-adaptive clothes and 7.81% on FNC-adaptive, but 76.56% on AT-adaptive.
- **SAC and NAPGuard** have physical ASRs *identical to undefended* in every column of Table 4. They apparently remove nothing when the "patch" is body-sized clothing. That is my reading of the table; the paper does not comment.
- **Jedi** is strong digitally (17.24 AP on Ensemble) but reaches 87.5% physical ASR. The authors attribute this to the less realistic 3D rendering.
- **Viewing angle (Fig. 6):** defenses do best at ±90° (side view). At the front view (0°), every defense is above 80% ASR.
- **Distance (Figs 7–8):** LGS and UDF improve beyond 6 m. Averaged over all angles, ASR stays above 20% at every distance.
- **Inconsistency:** the abstract and conclusion say 96.06% undefended ASR, but Table 4 and Fig. 6 give 96.09%.

## Adaptive-Attack Evaluation
- **Partial.** Defense-specific adaptive optimization was run only for **AT and FNC**, the two that resisted transfer. No BPDA was needed or used for the non-differentiable preprocessors (LGS, IDBD, Jedi, SAC, NAPGuard, APE, UDF). They were broken by transfer from an ensemble of undefended+AT+FNC, which makes the result a *lower bound* on attack strength. Lesson: an **ensemble over defended models** is a cheap, strong adaptive baseline.

## Cost
- Attack-side: pytorch3d rendering plus mmdet with CUDA, 100 epochs. Runtimes are not reported. Physical fabrication means printing fabric and tailoring clothes. Defense inference costs are not reported.

## Relevance to the Project
- **YOLOv8n / YOLO11n / YOLO26n:** not tested. Its value is as a **threat-model warning**: our patch-localizing defenses (blind_patch_recover, any SAC/NAPGuard-style plugin) will probably fail against large-coverage or texture attacks, just as SAC and NAPGuard did here.
- It also cautions against trusting Jedi- or entropy-style "universal property" defenses that APDE called relatively robust.
- **Cite it for:** "patch size is an overlooked evaluation axis" (κ sweep); "an ensemble over defended models transfers to unseen defenses"; "digital-only defense results can overstate physical robustness" (Jedi); "ℓ∞ adversarial training is the strongest of the nine yet still broken by adaptive clothes" (64.84–76.56% ASR).

## Bad Triangle Plugin Fit
- **Kind:** attack / evaluation axis, not a defense.
- **Cheap adoption:**
  - (i) A **patch-scale sweep** κ ∈ {1.0, 1.1, ..., 1.5} in our eot_pgd/patch attack, with patch resolution held fixed. **Effort S, CPU ok.**
  - (ii) An **ensemble-over-defenses EOT** attack: optimize one patch against the undefended model plus N defended pipelines, then test on the held-out defenses. **Effort M, CPU slow; use Colab.**
- **Full Texture3D** needs pytorch3d, a person mesh and a GPU: **effort L**, Colab-only, and out of scope for a COCO-image mAP benchmark.
- **vs our defenses:** none of our purifiers were tested. JPEG and bit-depth are unlikely to survive a body-sized texture, but that is my expectation, not a paper result.

## Open Questions
- Would PAD, NutNet or ObjectSeeker survive clothing-scale attacks? None were evaluated. ObjectSeeker's threat model excludes them by construction.
- How much does the κ effect transfer to YOLO-family single-stage detectors?

## Evidence Confidence
pdf_verified: full arXiv v1 read (§1–6, Tables 1–4, Figs 1–8). Repo README checked. Read 2026-11-19.
