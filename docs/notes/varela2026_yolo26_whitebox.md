# Paper Review: Varela 2026 YOLO26 White-Box (Part I) — attack-cost map of YOLO26n, including the one2one gradient-detach trap

## Citation
Christian David Varela (Psypher Labs). "Gradient Descent on the Picture: The White-Box Attack Surface of a Real-Time Object Detector. YOLO26 Under White-Box Access, Part I of III: the attacks." Self-published PDF, September 2026, https://christian-varela.com/p1-threat-map.pdf. **Not peer reviewed.** Parts II (verification, `varela2026_yolo26_verifier.md`) and III (defence, `varela2026_yolo26_locate_and_mask.md`) were found and read 2026-12-03; all three PDFs are in `docs/papers/varela2026_yolo26_p{1,2,3}_*.pdf`, and the code, weights and result files are at https://github.com/dreamsudo/yolo26-purple-team-threat-map (MIT).

## Problem
How small a change buys each attacker goal against a current detector (YOLO26n) under full white-box access: suppression, targeted insertion, box displacement, duplication, universal and photographic patches. Also: whether each change survives saving as an image, JPEG, resampling and moving.

## Method / Main Argument
- One checkpoint (yolo26n.pt) is run two ways. **cfgA**: library default, the one-to-many head + classical NMS. **cfgB**: `nms=False`, which "sets the head's end-to-end flag and runs the one-to-one head with no suppression". The paper says the selection happens in `Detect.forward` (nn/modules/head.py) and `nn/autobackend.py`, and that NMS was confirmed at the kernel (torchvision.ops.nms called once per image only on the default path).
- All objectives are written on **raw logits**, not sigmoid scores: the sigmoid derivative has a median of 2.46e-07 on background positions vs 0.210 above threshold.
- PGD (step = budget/16, 120 steps, random start, 3 seeds) for L-inf. Signed-gradient patch optimization. Universal patches: 500 steps, 8 images per step, sign-vote + momentum 0.9, EOT over rotation/lighting/blur/noise/resize.
- Validation-first methodology: unbounded attack must hit 100%; random-noise floor; step/iteration calibration; finite-difference gradient check.

## Exact claims about the detach (quoted)
- Sec. IV summary: "a gradient path validated against finite differences, because **the library detaches the suppression-free branch in training mode** and an attack written the obvious way reports the model as robust."
- Sec. IV, validation paragraph: "**Attacks run in evaluation mode. In training mode the library detaches the suppression-free branch (Detect.forward)**, so a white-box attack written the natural way optimises nothing and reports the model as robust; the validation rules that out."
- Validation numbers: autograd input gradient vs float64 central differences, 32 pixels, max relative error 1.3e-08; five random directions 9.3e-07. The "differentiable handle's raw logits differ from the stock path by at most 4.3e-04 (relative 6.3e-06) on 16 images, with no change to any detection set."
- Versions: **ultralytics 8.4.144, torch 2.14.0, torchvision 0.29.0, OpenCV 5.0.0, Python 3.12.13**, macOS-26.6.2-arm64. Optimized on Apple GPU, scored on CPU. Checkpoint sha256 9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef; 2,408,932 params fused (2,572,280 with both heads).
- **"Suppression once fixed": not reported as a before/after comparison.** The paper gives no number for the broken (detached) path. It reports only results with its validated gradient (below).

## Experimental Setup
COCO val2017 split once by seed: 500 tuning, 500 universal-patch training, 1,000 held, 3,000 sealed. Per-image attacks on the first 100/50 tuning images (eligible counts given per result). "Blanked" = no detection ≥ 0.25. Wilson 95% intervals on every rate; seed-mean intervals. Digital only, nothing printed.

## Results (as read)
- Unbounded sign-gradient: 1.000 of images blanked (Wilson [0.962, 1.000]), median 7 steps, cfgB.
- Random noise floor: blanking 0.134 at 32/255; ~none at ≤4/255.
- L-inf PGD blanking (Table 1, 97 images, 3 seeds), cfgB: 0.385 / 0.670 / 0.814 / 0.928 / 0.983 at 0.25 / 0.5 / 0.75 / 1.0 / 1.5 /255. cfgA: 0.282 / 0.609 / 0.793 / 0.898 / 0.997. Held split at 1/255: 0.93.
- 8-bit rounding at 1/255: 0.845. **JPEG q90 at 1/255: 0.052**; 2/255 also 0.052.
- Ablation: cfgB head output + classical NMS vs top-k: zero disagreements in 485 paired comparisons, so "the exposure resides in the learned head".
- **Per-image suppression patch** (49 tuning images, 1 seed, centre): 1% area ≈ a third blanked, 4% ≈ three in four, 10% ≈ nine in ten, 25% all. Grey/noise squares ≈ nothing. (Given in prose and Fig. 18; no table.)
- Universal patch is **fabrication** (insert a person), not suppression (Table 2, 39 eligible held images, 3 patches): 2% 0.316, 4% 0.897, 6–10% 0.974, 16% 0.966. "On the patch" 0.641 at ≥6%.
- EOT hardening helps only for rotation (25°: 0.86 vs 0.17) and heavy blur; patches survive every JPEG quality tested.
- Targeted placement: person at a chosen box 0.904 at 4/255. Displacement 0.290 at 4/255. Duplicates 0.551 at 1/255.
- **No universal suppression patch result is reported.** Our setting has no direct counterpart.

## Adaptive-Attack Evaluation
On the attacker side this is a model evaluation, not a defense evaluation, but it applies the Athalye checklist itself: unbounded → 100%, random-noise floor, budget monotonicity, convergence plateau, finite-difference gradient check, grey/noise patch controls. Defenses are deferred to Parts II/III.

## Cost
Image-specific perturbation tool ≈ "about a minute per photograph" (Apple GPU). Per-image PGD 120 steps; universal 500 steps × 8 images. Training compute otherwise not reported.

## Relevance to the Project (YOLOv8 / YOLO11 / YOLO26)
- Shows YOLO26n is **not** inherently hard to attack: 1/255 L-inf blanks 0.93, and per-image patches of 4–10% blank 75–90%. So our 16.3% / 11.6% universal-suppression numbers more likely reflect our attack or our setup than real robustness. Caveat: no universal *suppression* result exists for direct comparison.
- Head/version subtlety: in 8.4.144 the default `predict()` is one2many + NMS (cfgA). In our lab install (8.4.41) the default is the one2one head (see below). Whichever head the evaluator uses must be the head the attack optimizes.

## What This Means for Bad Triangle
- Before evaluating any defense on YOLO26, add Varela's validation gate: (1) finite-difference check of the attack gradient; (2) raw-logit match between the differentiable path and stock `predict()`; (3) unbounded attack → mAP50 ≈ 0; (4) noise/grey patch control. Write losses on logits, not sigmoid.
- **jpeg_preprocess**: Varela's 0.052 survival at q90 means JPEG will look strong against small-eps L-inf `eot_pgd` but not against patches (patches survived every JPEG quality). Evaluate JPEG against patches plus BPDA, not only against small eps.
- **Patch-recover/inpainting**: the photographic "stealth" patch (8/255 from a real crop, 0.97 fabrication, SSIM 0.81) is the natural adaptive attack against localizers that look for unnatural textures.
- Report Wilson intervals per image and keep a held split (282 COCO person images: tune on part, report on the rest).

## Code Verification (2026-11-19)
Read-only inspection of the lab box. No writes, installs or state-changing git commands. Installed: **ultralytics 8.4.41, torch 2.11.0+cu130, Python 3.13** (`~/Adversarial_Patch/.venv`).

**1. Does ultralytics detach the one2one branch? CONFIRMED, but not only in training mode in our version.**
`.venv/lib/python3.13/site-packages/ultralytics/nn/modules/head.py`, `Detect.forward`:
```
146  def forward(
...
150      preds = self.forward_head(x, **self.one2many)
151      if self.end2end:
152          x_detach = [xi.detach() for xi in x]
153          one2one = self.forward_head(x_detach, **self.one2one)
154          preds = {"one2many": preds, "one2one": one2one}
155      if self.training:
156          return preds
157      y = self._inference(preds["one2one"] if self.end2end else preds)
```
In 8.4.41 the detach (line 152) is **unconditional**. It fires in both train and eval mode, so the one2one scores never carry a gradient to the image through the stock forward. Varela's wording ("in training mode") matches **current upstream main (8.4.215)**, fetched from GitHub raw, line 196: `x_detach = [xi.detach() for xi in x] if self.training else x  # detach keeps one2one out of the backbone`. Varela's exact version 8.4.144 was not available to inspect. Also in 8.4.41: `Detect.fuse()` (lines 249–251) sets `self.cv2 = self.cv3 = None` (removes the one2many head), and `engine/predictor.py` lines 395–399 only override `model.end2end` if `args.end2end` is set (default.yaml line 59: unset). So default `predict()` here runs the **one2one** head, unlike Varela's 8.4.144 cfgA default.

**2. Was our attack affected? NOT AFFECTED on the one2one path. The detach does not explain the low YOLO26 number.**
`~/Adversarial_Patch/experiments/ultralytics_patch.py` (1,538 lines; fix added in commit ad519ff, 2026-04-13, "v26 one2one gradient fix"):
- Lines 477–479 (docstring): "The Detect head internally detaches feature maps before passing them to one2one_cv2/cv3, which breaks gradient flow (grad_fn is None…)".
- Lines 488–492: a forward **pre-hook** on `inner_model.model[-1]` captures the live feature list *before* `Detect.forward` runs: `captured["x"] = list(x) ...`.
- Lines 496–502: `with torch.inference_mode(False), torch.enable_grad(): inner_model.train(); inner_model(image_bchw)`, then `inner_model.train(was_training)`.
- Lines 511–512: `cls_preds = [detect_head.one2one_cv3[i](x[i]) for i in range(len(x))]`. This re-applies the one2one class head to the non-detached features, so the gradient reaches the patch. Line 515 raises an error if `grad_fn is None`.
- Lines 573–575: for v26 with `loss_source` auto/one2one, `predict_with_grad` delegates to this function.
- Train-mode side effects: the model is fused during the clean `yolo.predict()` pass (lines 1069–1077; AutoBackend `fuse=True`, autobackend.py line 166; BatchNorm folded and deleted in tasks.py lines 235–240) before optimization starts, so `train()` should not switch BN to batch statistics. Inference from code; not executed.
- **Results** (outputs/*/results.json): headline `yolo26n_patch_v2` = 16.3% with `"loss_source": "one2many_scores"`. Explicit one2one run `yolo26n_patch_v3_one2one` = **11.6%** (`one2one_scores`). Logsumexp run `yolo26n_patch_v4_logsumexp` = 20.9% (`one2many_scores`). Even with the detach bypassed, suppression stayed low.
- Caveat on "one2many": `restore_v26_one2many_head` (lines 464–465) sets `detect_head.cv2 = detect_head.one2one_cv2; cv3 = one2one_cv3`. Under 8.4.41 the "one2many" ablation path is therefore one2one weights on non-detached features, not a separate head. That contradicts the README's explanation (README lines 79/218: one2many vs one2one "architecturally separate"). But the results were produced on Colab (`device: cuda`) with an **unrecorded ultralytics version**. If that version kept the real one2many head and defaulted `predict()` to one2many + NMS (as Varela reports for 8.4.144), the attack would have targeted one head and been scored on another. **Unclear; the Colab version must be checked.**
- Loss note: `detection_loss` applies `.sigmoid()` before top-k (lines ~656–657). Varela argues this is weak away from threshold, but top-k focuses on already-high scores, so impact is uncertain.

**Bottom line:** the detach claim is **confirmed** (head.py line 152). Our hook-based attack correctly bypasses it, so gradient masking from this detach is **not** the cause of the 11.6–16.3% YOLO26 results. Remaining suspects (untested): head mismatch between attack and evaluator across ultralytics versions on Colab, sigmoid-space loss, small patch (100 px), and the lack of a finite-difference / unbounded / budget-sweep validation.

## Open Questions
- Which ultralytics version ran the April 2026 Colab YOLO26 jobs, and which head did `predict()` use there?
- Does a per-image YOLO26 patch in our code reach Varela's ~75% at 4% area? That is the quickest validation of our pipeline.
- Varela offers no universal-suppression result. Is universal suppression on YOLO26 truly harder than fabrication?

## Evidence Confidence
pdf_verified. Full 19-page PDF text read (pdftotext). Self-published, not peer reviewed. Code verification done on the live lab install, read-only. Date read: 2026-11-19.
