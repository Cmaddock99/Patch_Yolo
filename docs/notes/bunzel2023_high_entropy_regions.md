# Paper Review: High-Entropy Regions (Bunzel 2023) — edge/entropy-based patch localisation and masking

## Citation
- Title: Adversarial Patch Detection and Mitigation by Detecting High Entropy Regions
- Authors: Niklas Bunzel, Ashim Siwakoti, Gerrit Klause (Fraunhofer SIT / ATHENE, Darmstadt)
- Venue/year: DSN Workshops (DSN-W) 2023, pp. 124-128 (5-page workshop paper)
- ID: doi 10.1109/DSN-W58399.2023.00040
- Open copy: **none found**. Unpaywall and OpenAlex say closed. Semantic Scholar has no PDF. The Fraunhofer Publica record (publica.fraunhofer.de/handle/publica/450755) carries only the abstract. IEEE/CSDL are paywalled.
- Code: none found.

## Problem
- From the abstract: real-world adversarial patches that make detectors miss real objects or detect non-existent ones. Uses a subset of APRICOT (physical printed patches, mostly appearing-type, aimed at COCO detectors) and MS COCO.
- Detectors used: **not available** (abstract does not say).

## Method (from abstract + third-party descriptions only)
- Abstract: "a novel detection approach for real-world adversarial patches based on edge detection", built on the premise that "patches are high entropy regions featuring many edges and details".
- PAD (Jing et al., CVPR 2024, arXiv 2404.16452) groups it with Jedi as an "entropy-based defense" that achieves "patch localization by identifying high entropy kernels and patch shape reconstruction". It notes that "the entropy threshold setting requires prior knowledge of the distribution for clean data and patches". PAD Sec 2 says [7] and Jedi "use entropy to locate patch areas".
- The title implies a "mitigation" step (masking or removal after localisation). The specifics (edge detector, window sizes, thresholds, fill method) are **not available**.
- Not enough detail to reimplement from the paper. A reasonable stand-in is Jedi (CVPR 2023, open code), the closest documented entropy-localisation method.

## Experimental Setup
- Datasets: "a subset of the APRICOT and MS COCO datasets" (abstract). Subset sizes, detectors, patch types, baselines: not available.

## Results
| Metric | Value | Source |
|---|---|---|
| Patch localisation IoU on patched samples | "over 88%" | abstract |
| Detection restoration (mAP / ASR) | not available | — |
| TPR/FPR/AUC for the alarm | not available | — |
| Clean-image false-mask rate | not available | — |

- I can't tell whether the method restores detections or only localises. "Mitigation" in the title suggests masking, but there are no numbers.

## Adaptive-Attack Evaluation
- Unknown (full text not read). A 5-page workshop paper is unlikely to include one, but that is an inference, not a reading.
- Related evidence against the entropy premise in general (not this exact method):
  - NutNet (CCS 2024, Sec 5.2-5.3) reports that entropy-based Jedi is inconsistent, sometimes lowers clean and attacked AP, and "high entropy does not necessarily indicate adversarial patches; ... scaling or blurring can further reduce patch entropy".
  - PAD says complex backgrounds confuse entropy-based methods.
  - An adaptive attacker can simply add a smoothness/total-variation or low-entropy term, which most patch attacks already partly include.

## Cost
- Edge detection + entropy maps are classical image operations, so they are probably cheap and CPU-friendly. No runtime numbers are available.

## Relevance to the Project
- The premise (high-frequency, high-entropy patch) matches Colin's existing jpeg/bit-depth/median preprocessors and his blind patch-recover. An entropy/edge mask is a natural "classical mask source" baseline to feed into the inpainting plugin.
- Evaluate it against a **smooth or low-TV patch variant** of Colin's universal patch, plus a cluttered-background set (COCO), to reproduce the known failure mode.
- Fairness note: entropy thresholds need clean/patch distribution calibration (PAD's critique). Calibrate on held-out data, not the test set, and report the clean false-mask rate.

## Bad Triangle Plugin Fit
- Kind: patch-removal (classical localisation mask) with an implicit alarm (any region above threshold).
- Effort: S, if implemented as a Jedi-style entropy-window mask (open Jedi code), since this paper's own algorithm can't be reproduced from the abstract.
- CPU ok? Yes.
- Needs: threshold calibration on clean COCO, plus a smooth-patch attacker variant for honest testing.

## Open Questions
- Exact algorithm (edge operator, window, threshold), detectors, subset sizes, restoration metrics: all need the full text. Ask Colin whether he has IEEE access, or email the authors.
- How does this differ from Jedi (same year)?

## Evidence Confidence
abstract_only (full text unavailable: closed access, no repository copy found; method characterisation partly from PAD, CVPR 2024), read 2026-11-21.
