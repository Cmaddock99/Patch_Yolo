# Paper Review: Varela 2026 YOLO26 White-Box (Part III) — Locate and Mask: a training-free patch localiser from a photographic denoiser, attacked at its own statistic

## Citation
Christian David Varela (Psypher Labs). "Locate and Mask: Training-Free Adversarial Patch Removal from a Photographic Denoiser. YOLO26 Under White-Box Access, Part III of III: the defence." Self-published PDF, September 2026, https://christian-varela.com/p3-locate-and-mask.pdf (local copy `docs/papers/varela2026_yolo26_p3_locate_and_mask.pdf`). **Not peer reviewed.** Code, weights (denoiser, crop classifiers, retrained keys), patch files and per-frame result files: https://github.com/dreamsudo/yolo26-purple-team-threat-map (**MIT license**; pinned to ultralytics 8.4.144, torch 2.14.0, Python 3.12). Companions: Part I `varela2026_yolo26_whitebox.md`, Part II `varela2026_yolo26_verifier.md`. Read in full 2026-12-03.

## Problem
Can the Part II verifier (a denoiser trained only on clean photographs) say *where* a patch is, so the patch can be removed rather than just reported? And what does that localiser cost an attacker who knows it is there?

## Method / Main Argument
- **The map:** a small U-Net (about 1.0M weights, Part II) predicts noise added to clean photographs at 8 noise levels. Its squared prediction error per pixel, averaged over levels, is the residual. It is low where the content is a photograph and high where it isn't. Computed once per frame on 25 native tiles.
- **The localiser:** square windows at 3 sides (128 / 157 / 202 px = 4 / 6 / 10% of the frame), stride 8, score = best window's mean residual above the frame's median (integral image). Each side's threshold is the 95th percentile on 500 clean tuning frames. Flag if any side exceeds; the side with the largest z-score names the size and its best window the place. **That window is painted grey and the detector runs again.** Nothing is trained on an attack; only the 3 sides are set in advance.
- **Two more checks for what the map can't see:** (1) a small person / not-person crop classifier on every reported person box (catches the patch cut from a real photograph); (2) a random resample at ingest (scale 0.85–1.15, shift ≤ 12 px, bilinear, JPEG q90, fresh draw per frame), which removes small bounded (L-inf) fields.
- **The stack:** resample → localiser + grey mask → classifier + box mask.

## Experimental Setup
YOLO26n (suppression-free one2one head; both heads said to behave the same), COCO val2017 letterboxed, split once into tuning and held sets. Thresholds set on 500 clean tuning frames and never moved. Measured on 1,000 clean held frames and, per attacked family, 487 held frames **with no person in ground truth**. Families: 4/255 and 16/255 full-frame fields solved per frame; a universal patch at 10 / 6 / 4% of the frame; that patch refined against the Part II residual for 300 and 2,000 steps; that 2,000-step patch refined a further 300 steps against the localiser's own statistic; a photographic patch (a real-photo crop with a change of at most 8/255) and its unchanged crop as control. **Every attack is fabrication (make a person appear); no hiding / suppression patch is tested.** Wilson intervals; directed AUC with frame-bootstrap intervals.

## Results (as read)
- **Table 1, flagged / fabricated person still there after the grey mask:** universal 10% 1.00 / 0.02 (text: 0.021), 6% 1.00 / 0.01, 4% 1.00 / 0.01; refined against the residual 300 steps 1.00 / 0.02, 2,000 steps 0.99 / 0.04; **refined against the localiser 0.07 / 1.00**; photographic patch 0.05 / 0.98 (clean rate); 4/255 field 0.05 / 1.00, 16/255 field 0.04 / 1.00. The chosen window overlaps the pasted patch by > 0.9 on nearly every frame and names the patch's own size.
- **Survives the ingest resample:** universal patches 0.95–0.98 (built with resampling in training), 4/255 field 0.19, 16/255 field 0.45, residual-refined 2,000-step patch 0.26, **localiser-refined patch 0.11**.
- **Pushed further (Table 2, 200 held frames per condition):** a randomly placed patch is found as often as a centred one; at 2% of the frame the patch still fabricates on 0.67 of frames and is found on all; at 1% it no longer fabricates (0.03) and is still found; two patches are found one after the other; JPEG q50 drops the flag rate to 0.985. **Grey fill beat inpainting**: inpainting kept fewer clean detections and removed the patch no better ("inpainting invents content the detector can read").
- **Clean cost:** 0.048 of clean held frames flagged; on those, 0.87 of detections survive the grey square; no masked clean frame gained a false person; fewer than 1 detection in 100 lost overall. Seeds: clean flag rate 0.048 / 0.048 / 0.049 across draw seeds.
- **SAC beside it** (official COCO weights, completion on, own thresholds, same frames): finds the 4% universal patch on 0.96 of frames, but **not the 6% or 10% patches** (sides exceed its largest completion square) **nor any refined patch**; clean flag rate 0.057; keeps 0.998 of genuine detections on clean frames.
- **Crop classifier:** photographic patch's boxes vs genuine person boxes AUC 0.98 (two held-out classifiers agree); misses the universal patch entirely (it reads as a person). Re-solving the photographic patch with the classifier in the objective inside 8/255: still caught on every held frame.
- **Joint box score** (residual or classifier, each at 2.5% of genuine boxes): flags 0.054 of genuine person boxes; catches the photographic, universal and residual-aware patches almost completely; catches the localiser-refined patch on 0.01 of boxes.
- **Stack:** each family falls at the stage built for it; the localiser-refined patch falls at the resample (0.11 survive the first stage); **0.81 of genuine detections kept through all three stages.** Denoiser purification instead of the resample keeps only 0.75 (lighter setting) vs the resample's 0.83.

## Adaptive-Attack Evaluation
Partly adaptive. (1) Patches refined against the Part II residual: still found (lowering the residual under a box didn't lower the window contrast). (2) **One refinement against the localiser's own window statistic** (300 steps from the 2,000-step patch, worst window over the 3 sides minus the outside mean, thresholds fixed before the run, matched control without the term): still fabricates on every held frame, flagged on only 0.07. The paper concludes the localiser alone is "a cost, not a barrier" (about 2,300 refinement steps with the denoiser's weights). (3) The crop classifier was attacked inside the photographic budget and held. **Not done:** no attack adapted to the whole stack, and no attack trained through the ingest resample (EOT over its random draw). The claim that "the stack holds" against the localiser-refined patch rests on that patch having lost its resampling robustness during a refinement that didn't include the resample; the paper says no arm isolates that cause and calls this "the first point on that cost curve, not its end".

## Cost
Map ≈ 0.50 s per frame (median) on the author's laptop GPU: 8 denoiser passes over 25 tiles (Part II: 200 passes of a 1.0M-weight U-Net on 128×128 tiles per frame); the window search is negligible. Batching didn't help on that GPU. No training on attacks; the denoiser was trained once on clean photographs (Part II). CPU time not reported.

## Relevance to the Project (YOLOv8 / YOLO11 / YOLO26)
- **The closest published work to ours:** same detector (YOLO26n), same defense shape (find the patch, erase it, run the detector again), with an adaptive attack on the finder. Different threat: his patches **create** people, ours **hide** them; none of his numbers transfer directly.
- **Same lesson as ours:** a single finder falls to an attack aimed at it. His localiser: 1.00 → 0.07 flagged after one refinement. Ours: `sac_ft_n0`'s gain 39 → 2 AP50 points under `adaptive_v1`; `selfat_v2_n0` kept 42% / 46% under `adaptive_v2` (Results Tables §S; `adaptive_v3` pending).
- **SAC's square prior misses large patches** in his test too, matching ours (`sac_ft` found none of the large `adaptive_A` patches; `completion_check_v1` STOP).
- **It reads a different property than our finder.** Ours is a learned segmenter of patch appearance; his reads "not a photograph" and needs no attack data. A patch trained to beat ours has never seen his, which makes a combined defense worth testing.
- **MIT code with weights**, unlike SAC's unlicensed code: the denoiser and localiser can be wrapped as a YBT defense plugin. The localiser only reads pixels, so it doesn't need his ultralytics 8.4.144 (our stacks stay at 8.4.23 / 8.4.41).

## What This Means for Bad Triangle
- **Cheapest test, no training:** a YBT defense row wrapping his released denoiser + localiser (grey fill, his thresholds first; re-fit the per-side nulls on our clean practice photos), run on the practice sets against r3_20k, `v2_A_orth` and `adaptive_v3`'s pick. Report flag rate, overlap with the pasted patch, recall / AP50 after the mask, and the clean cost. Go if it finds the patches built to beat our finder. Needs its own `RULE.md`; NUC CPU time per photo to be measured first (a few-photo timing probe).
- **If it finds them:** a stacked defense (our finder's mask ∪ his window, with and without his ingest resample), then an adaptive attack through the whole stack with EOT over the resample. That's the test this paper didn't run, on the hiding patches it didn't study.
- **Grey vs inpaint:** our erase step inpaints (Telea). His fabrication result favours grey. For hiding, the person under the patch must come back, so measure it: an `--fill grey|inpaint` option on the practice sets (clean cost and recovered AP50).
- **Our patches carry a TV penalty** (`tv_weight 0.02`), which smooths texture, the property his map reads. Check whether our patches stand out in his residual map as much as his do before assuming his numbers carry over.

## Open Questions
- Do hiding patches (r3_20k, `v2_A_orth`) stand out in the residual map as much as his fabrication patches (median about 8 SD above clean frames)?
- Do our patches, trained with scale jitter, survive his ingest resample (his universal patches survive 0.95–0.98)?
- How fast is the 200-pass map on the NUC CPU?
- Does the "stack holds" result survive an attacker who trains through the resample and the localiser at once?

## Evidence Confidence
Medium. Single author, self-published, one detector, COCO only, fabrication only, one refinement against the localiser. But the method is careful (thresholds fixed on a tuning split before scoring, held-out frames, matched controls, Wilson intervals, three draw seeds), the limits are stated, and the code, weights and per-frame records are released, so every row can be checked.
