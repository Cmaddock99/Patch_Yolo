# Paper Review: Varela 2026 YOLO26 White-Box (Part II) — The Residual Is Not a Secret: limits of denoiser-based verification

## Citation
Christian David Varela (Psypher Labs). "The Residual Is Not a Secret: Limits of Denoiser-Based Verification for Object Detectors. YOLO26 Under White-Box Access, Part II of III: verification." Self-published PDF, September 2026, https://christian-varela.com/p2-verifier.pdf (local copy `docs/papers/varela2026_yolo26_p2_verifier.pdf`). **Not peer reviewed.** Code, denoiser checkpoints, keys and result files: https://github.com/dreamsudo/yolo26-purple-team-threat-map (**MIT license**). Companions: Part I `varela2026_yolo26_whitebox.md`, Part III `varela2026_yolo26_locate_and_mask.md`. Abstract, Sections III-D and V, the conclusion and targeted passages read 2026-12-03; the full verifier measurements (Section IV) were skimmed.

## Problem
What can verify a box the detector reports when the attacker holds the detector's weights? Which checks can't hold at all, which one can't be evaded, and what does a check outside the detector cost the attacker?

## Method / Main Argument
- **Nothing computed inside the detector can hold** against a white-box attacker: any differentiable statistic of the forward pass (the paper builds and attacks several, e.g. a noise-recovery probe) is one more term in the attack loss. Stacking such checks doesn't help (they all read the same picture); a second model helps only until transfer catches up.
- **The one unevadable test reads the attack's goal state**: the "quiet-output" test fires when the frame's strongest logit is below the reporting line, which is exactly the total-suppression attack's success condition. It's only usable when that goal state is rare on clean frames (Axelsson's base-rate argument; Tramèr's detection-classification reduction).
- **A check outside the detector:** a U-Net (1,013,091 weights) trained only to predict noise added to clean photographs at 8 levels. Its prediction error (the residual) is high where the pixels aren't a photograph. A box scores the mean residual under it. Scored as directed AUC and as the catch rate at the threshold that flags 5% of genuine boxes.

## Experimental Setup
YOLO26n (cfgB, suppression-free head), COCO val2017, the tuning / held split of Part I. Attack families reused from Part I as files and frames: 4/255 and 16/255 fields, the universal fabrication patch at 10 / 6 / 4%, residual-refined versions, the photographic ("stealth") patch. Some measurements rest on 25 tuning frames; the box score was repeated on the held split (487 attacked frames per family against 1,435 genuine boxes).

## Results (as read)
- **Quiet-output test:** total suppression succeeded on 19 of 20 tuning frames and the test fired on those 19; it fires on 0.040 of clean tuning frames (20/500, 10 of them genuinely empty); clean empty-frame rate 0.028 (held). **Selective removal** (remove one object, keep the rest) succeeds on 0.867 of frames at 1/255 (26/30) and the test catches 0.038 of those (1/26). Clean base rates of other goal states: two overlapping same-class boxes on about a quarter of frames, a box off its object on 0.45.
- **Floors:** the network's own floor is 3.76/255; the readout floor is **11.7/255**, because genuine boxes vary with a standard deviation 130× the noise-draw spread. So the bounded fields sit below what the residual can resolve (the adversarial 16/255 field is read at AUC 0.68).
- **Universal patch:** separated at AUC 0.94 (attacker unaware). **A zero-parameter total-variation score reaches AUC 0.858 on the 10% patch**, within a few points of the denoiser; Laplacian variance and high-frequency share do nearly as well; the denoiser adds a few points at 10% and nothing at 4%.
- **Photographic patch:** passes, correctly (its region is a photograph).
- **Attacked with its own weights:** 300 refinement steps with the residual in the objective move evasion by a point or two at 9× the compute; 2,000 more steps raise evasion to 0.10 (100 held frames, one patch per arm). Per box on the held split: public patch caught on 0.98 of boxes, 300-step 0.96, 2,000-step 0.91. The Part III window-statistic patch passes on every box.
- **No key to rotate:** 4 independent trainings agree with the deployed network on every flag; 4 keys trained on secret synthetic-texture profiles agree at 0.999. The residual is a property of the content, not of the network reading it.
- **Cost:** 25 passes per probe on 128×128 tiles, 8 probes = 200 passes per frame (Part III: about 0.5 s per frame on a laptop GPU).

## Adaptive-Attack Evaluation
Yes, for the verifier: the residual is put in the attacker's objective (300, 2,000 and 2,500 refinement steps with a matched control without the term), and the result is reported as a price curve, not a pass. The paper says the price holds only for the budgets measured. The detector-internal checks of Section III are each attacked with their full specification.

## Cost
Training: one small denoiser on clean photographs (an hour per retrained key is mentioned in Part III). Inference: 200 small-U-Net passes per frame. No attack data needed.

## Relevance to the Project (YOLOv8 / YOLO11 / YOLO26)
- **Our attack is selective removal** (hide people, leave the rest of the frame), which is exactly the case the paper shows an output-only alarm can't catch (0.038). Useful framing for any write-up: no check on the detector's output can flag a universal hiding patch without flagging normal frames.
- **"Every check inside the detector is one more loss term"** matches Athalye 2018 / Tramèr 2020 and our own results: the learned finder's protection shrank under each adaptive attack.
- **Learned verifiers have a price, not a guarantee:** the same framing as our "protection kept" numbers.
- **A texture statistic as a free baseline:** total variation nearly matched the denoiser on universal patches. A TV / Laplacian-variance localiser is a zero-cost comparison row for our finder. Our patches carry a TV penalty (`tv_weight 0.02`), so check how far they stand out first.
- **Retraining doesn't make a moving target** for a residual reader. Randomising which network reads the residual buys nothing.

## What This Means for Bad Triangle
- Any future attack-detection row should be reported as a price curve under an adaptive attack (evasion vs refinement steps with the check in the objective, matched control), the way this paper and our `adaptive_v*` studies do.
- If a residual or texture localiser is added (Part III note), compare it with a zero-parameter TV / Laplacian-variance window score on the same photos.

## Open Questions
- How far do our hiding patches, trained with a TV penalty, sit above clean content in the residual (and in plain TV)?
- Does the 11.7/255 readout floor change on INRIA's larger, closer people?

## Evidence Confidence
Medium. Single author, self-published, one detector, one denoiser recipe; several Section III measurements rest on 25 frames. The argument in Section III is standard (white-box evaluation, base rates); the measurements are released with code and result files (MIT).
