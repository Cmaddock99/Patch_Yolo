# Paper Review: Signals Are All You Need — ELA / Haralick-texture patch detection + Chan-Vese segmentation + inpainting

## Citation
- Title: Signals Are All You Need: Detecting and Mitigating Digital and Real-World Adversarial Patches Using Signal-Based Features
- Authors: Niklas Bunzel, Raphael Antonius Frick, Gerrit Klause, Aino Schwarte, Jonas Honermann (Fraunhofer SIT)
- Venue/year: SecTL '24 (2nd ACM Workshop on Secure and Trustworthy Deep Learning Systems, at AsiaCCS 2024), pp. 24-34
- ID: doi 10.1145/3665451.3665530
- Open copy: Gold OA, CC-BY per Semantic Scholar/OpenAlex, but I couldn't retrieve it. dl.acm.org returned Cloudflare "Just a moment" 403s to curl, headless Chrome and the extractor. There is no Wayback copy of the PDF, the browser tool was not connected, and no arXiv or repository copy was found. **Colin can open it in a normal browser for free.**
- Code: none found.

## Problem (from the full abstract, Semantic Scholar)
- Patches that make detectors/classifiers miss objects, hallucinate objects or misclassify. Covers real-world patches (APRICOT), "textured digital" patches and "smooth digital" patches.
- Models: the abstract says "classifiers trying to solve a multitude of tasks". Exact models are **not available**. The real-world part uses APRICOT + MS COCO (detector-based dataset), but the abstract doesn't say which detector, if any, was evaluated.

## Method (from abstract)
- Handcrafted signal-processing features, two variants:
  1. **Error Level Analysis (ELA)**: JPEG re-compression residuals. Regions that recompress differently from the rest stand out (the same idea PAD uses with multi-quality recompression residuals).
  2. **Haralick texture features from the GLCM** (grey-level co-occurrence matrix).
- **Chan-Vese segmentation** on the feature map to outline candidate patch regions.
- **Mitigation**: inpaint the segmented region with signal-processing inpainting or a diffusion model, "so that the model can produce the correct prediction output".
- Window sizes, GLCM parameters, decision thresholds, how "accuracy" is computed (image-level vs region-level) and the inpainting models: **not available**.
- Reimplementable as a family from the abstract (ELA map or GLCM-feature map -> Chan-Vese -> inpaint), but not faithfully.

## Experimental Setup
- Digital: subset of ImageNet + ImageNet-Patch; subset of LFW + "meaningful adversarial stickers" (face recognition).
- Real-world: APRICOT + MS COCO.
- Subset sizes, baselines and models: not available.

## Results (abstract only)
| Setting | ELA | GLCM/Haralick |
|---|---|---|
| Digital (ImageNet-Patch; LFW stickers) | accuracy "between 93% and 86%" | "86% and 67%" |
| Real-world (APRICOT + COCO) | 80% accuracy | 81% accuracy |

- The metric is "accuracy", presumably clean-vs-patched detection accuracy (my interpretation). TPR/FPR/AUC and restored detector mAP/ASR after inpainting: **not available**.
- 80-81% accuracy on a binary task means a lot of false alarms or misses. That is far weaker than NutNet's or PatchGuard-Freq's separation, though those used different data.

## Adaptive-Attack Evaluation
- Unknown (full text not read). The abstract mentions no defense-aware attacker.
- Obvious bypass: ELA keys on JPEG-recompression inconsistency, so an attacker can apply JPEG to the patch during EOT. Recapture through a camera (physical) may also wash it out. GLCM texture keys on texture statistics, so a smoothness/TV penalty or natural-texture prior reduces the contrast. The abstract's "smooth digital" category suggests they looked at smooth patches, but the results are not split by category in the abstract.

## Cost
- Training-free classical features (ELA = one JPEG encode/decode + difference; GLCM is heavier per window). Chan-Vese is iterative, roughly seconds per image in typical scikit-image use (general knowledge, not from the paper). Diffusion inpainting is expensive, a GPU job.
- Runtime numbers: not available.

## Relevance to the Project
- ELA lines up neatly with the lab's existing JPEG preprocess: the same JPEG pass could also produce a residual map, i.e. an alarm and a mask source for patch-recover. That's cheap to try on Colin's universal patch at 25% of person height on COCO.
- GLCM + Chan-Vese gives a second classical mask baseline, next to entropy (Bunzel 2023) and NutNet (learned).
- For fair evaluation, report image-level TPR/FPR (or AUC) on clean vs patched COCO persons, *and* restored person AP50 after inpainting. Then rerun with an adaptive patch that includes JPEG in its EOT (the lab's EOT-PGD already supports transforms).

## Bad Triangle Plugin Fit
- Kind: attack-detection + mask source (feeds the patch-recover inpainting plugin).
- Effort: S for an ELA residual map + threshold/Chan-Vese (OpenCV + scikit-image). M if GLCM features and diffusion inpainting are added.
- CPU ok? Yes for ELA/GLCM/Chan-Vese (slow but fine offline). Partial if diffusion inpainting is used.
- Needs: calibration on clean COCO, and a JPEG-aware adaptive attacker.

## Open Questions
- Full numbers, detector(s) used, restoration results, per-patch-type breakdown: all need the PDF. It is OA, so Colin should download it from ACM DL in a browser and this note should be upgraded.
- Does ELA survive physical recapture (APRICOT 80% suggests partially)?

## Evidence Confidence
abstract_only (full abstract via Semantic Scholar; the PDF is CC-BY open access but blocked by Cloudflare from this machine), read 2026-11-21.
