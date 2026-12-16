# Adversarial Patch Research: next steps after the 66-paper read

November 21, 2026. This checks the plan in `00 START HERE.md` against everything we read (the 66 notes, `defense_evidence_matrix.md`, `Synthesis of 66 papers.md`) and against today's occlusion test. It replaces `Defense Deep Read - What to Build.pdf` (Nov 19), which only covered the first 15 papers.

## The short version

Most of the plan holds up. Five things change:

1. **Defense testing no longer has to wait for a better universal patch.** The papers that test defenses fairly (SAC, PBCAT, ASD, Feng 2022) attack each image separately, with the defense inside the attack. That attack is strong by design, and it's the same tool as the "adaptive attacker" we already planned. So build that first, on the NUC. The Colab universal patch becomes a parallel track (the "realistic threat" tier), not a blocker.
2. **Add a second test set: INRIA Person.** Most person-patch papers report on it (ODDR, PAD, NutNet, AntiStyler, UDF, TriPatch, LQA, AdvTexture). Our COCO set is hard for patches: of its 1,088 people, a third are under 10% of the image height (median 19%), so a patch at 25% of their height is a few pixels. INRIA's people are big, and its numbers let us compare with published results.
3. **PAD was left off the defense list.** The matrix marked it "build", and it has the best published YOLOv8n numbers (INRIA, person AP50 56.7 → 87.5 with a patch). It's back on the list.
4. **SAC moves up, as a test of our attacker.** A published two-loss attack breaks it (COCO mAP50 0.536 → 0.062). If our adaptive attacker can't break SAC the same way, the attacker is too weak, and every defense would look better than it is.
5. **Lower expectations in two places.** ASD's YOLOv8 result came from an adversarially trained YOLOv8 with a ResNet-50 backbone, and ASD is weak without that training. PBCAT relied on a robustly pretrained backbone, and none exists for YOLO. Both are still worth building; just don't expect the published gains on stock YOLOv8n.

## What the papers agree on (rules for every result from now on)

| Rule | Source |
|---|---|
| Report attack gain over a grey/shuffled patch of the same size, not the raw drop | AdvScene, PADetBench, Bayer 2026, our sweep |
| Attack every defense with the defense in the loop: straight-through gradients for steps you can't differentiate, averaging over randomness, a second loss against any patch-finder, a query attack where there are no gradients | Athalye 2018, Tramèr 2020, Feng 2022, Bryniarski 2022, PatchBandit |
| Strong attack settings: step schedule, restarts, a loss on raw scores (6–8× stronger than on squashed scores), same settings for every defense, worst case over attacks | AutoAttack, Corrupting Attention, APDE |
| For every defense: clean AP with the defense on, time per image, false alarms, unseen patch types, and false person boxes on a patch alone | APDE, DetectorGuard, InsCAT |
| Sweep patch size, and also report it relative to the person box's shorter side (our "25% of height" is about 50–60% that way) | Bayer 2026 |
| Treat full-body textures and small low-contrast multi-patches as separate threats; they break small-patch defenses | AdvTexture, AdvCaT, AdvTiles, LDAP |
| Retrained defenses must face fresh patches made against the retrained model | Bayer Higher-Order |

YOLO-Bad-Triangle already records mAP50, mAP50-95 and defense time per image. Still missing: results split by person/patch size, false alarms and patch-only false boxes, and the worst case over attacks.

## Next steps, in order

### 1. Upgrade the test bench (NUC, about one session)
- **INRIA Person test set** (288 positive test images). INRIA ships its own box annotations; the Thys 2019 repo only has YOLO labels for the train set. Use the real annotations, not "clean predictions as ground truth" (several papers do that, and it inflates results). The usual download, `ftp://ftp.inrialpes.fr/pub/lear/douze/data/INRIAPerson.tar`, is often down, so find a mirror. Needs writing: a dataset-prep script like `scripts/make_person_subset.py`, plus `configs/inria_test.yaml`.
- **Results by size:** person AP by person-height bin, and patch size reported both ways.
- **Patch-only false boxes and a worst-case summary** across attacks.
- *Done when:* clean, grey, shuffled and real-patch runs exist on INRIA and person282, with size bins, logged in MLflow.

### 2. Calibrate with published patches (NUC, cheap)
- Run APDE's released patches (94 types, in the repo) and our capstone patch on YOLOv8n against the grey/shuffled controls. This tells us whether any known patch hurts YOLOv8n beyond plain occlusion. PADetBench suggests it won't by much.
- Command (checked with `--dry-run`):
```
cd ~/YOLO-Bad-Triangle; set -a; . ./.env; set +a; export PYTHONPATH=src
./.venv/bin/python scripts/run_unified.py run-one --profile defense_research_v1 \
  --set attack.name=pretrained_patch --set attack.params.artifact_path=<patch.png> \
  --set defense.name=none --set runner.output_root=outputs/defense_research/apde_transfer \
  --set runner.run_name=<patch_name>
```
- *Done when:* a table of gain over the shuffled control for each patch family, on both test sets.

### 3. Build the per-image adaptive patch attack (NUC; the main build)
- Needs writing: a new YBT attack plugin (`adaptive_patch`) that optimizes a patch on each image at a set size relative to the person, and includes:
  - a person-class loss on raw scores;
  - a step schedule and restarts;
  - the defense inside the loop (straight-through gradients for non-differentiable steps, averaging over randomness);
  - the image saved as 8-bit inside the loop;
  - an optional second loss against a patch-finder, and an "orthogonal" mode for alarm-style defenses.
- **Calibration targets (must pass):**
  - JPEG and bit-depth collapse once gradients pass through them (Athalye);
  - SAC drops sharply under the two-loss attack (Feng);
  - undefended, it beats the grey control by a wide margin.
- CPU budget: develop on 50–100 images; full sets overnight.
- *Done when:* all three calibration targets pass and the attack is logged in MLflow.

### 4. Universal patch on Colab (in parallel with step 3)
- **Training data:**
  - INRIA train (614 images, big people; the standard);
  - plus COCO train2017 people taller than about 30% of the image.
  - Keep both test sets held out.
- **Code changes first (Adversarial_Patch):**
  - patch size relative to the person (opt-in flag);
  - a raw-score loss option;
  - a guard against a mistyped `--load-patch` path;
  - record settings and library versions;
  - point `colab_run.ipynb` at the private `Patch_Yolo-lab` repo.
- **Recipes to compare:**
  - our trainer;
  - the tiled-texture method (AdvTexture TC-EGA; MIT code), which the papers rate as the best cheap route to a placement-robust patch;
  - the localized loss with automatic weighting (LQA);
  - the box-overlap term (TriPatch) as an ablation;
  - Bayer's Higher-Order trainer (built on Ultralytics) as a reference.
- Run Varela's validation gate before trusting any trained patch: an unlimited patch must work, and gains must beat the noise floor.
- *Done when:* a universal patch beats the shuffled control by a clear margin on INRIA. The 10-point goal may not be reachable on COCO's small people; report by size.

### 5. Defenses, first wave (NUC)

| Defense | Why | Its own adaptive attack |
|---|---|---|
| SAC | released weights; calibration target | two-loss attack against its segmenter |
| AntiStyler | training-free, code, tested on YOLO11 | straight-through gradients + averaging over its random padding |
| NutNet | tiny autoencoder, code, strong on person patches | add its reconstruction loss to the attack |
| ODDR | training-free, CPU 0.04 s/frame | smooth, low-contrast patch that matches clean statistics |
| **PAD** (added) | best published YOLOv8n numbers; swap the large SAM model for a smaller one | whole-image recompression + straight-through gradients |
| ASD | blind, CPU-friendly; tested adaptively on YOLOv8 | frequency-suppression loss + low-dynamic-range patch (its paper's own attack) |
| Themis-style localizer | cheap mask source for our inpainting | first-layer energy penalty |

Every defense reports clean AP with the defense on, time per image, false alarms, and results on unseen patches (APDE).

### 6. Defenses, second wave (Colab)
- **PBCAT-style adversarial fine-tuning of YOLOv8n,** adding:
  - a meta-patch pool (MAT);
  - attacks on both class and box (Zhang 2019);
  - optional distillation to hold clean AP (KDAT);
  - evaluation with Bayer's fresh-patch loop.
- **Universal Defensive Frame** (with a grey-frame control) and **HARP** adapters as cheaper comparisons.
- **ObjectSeeker** (certified; slow, so run small and at low resolution).
- **DisPatch:** its code link is dead, so only reimplement it if it's still needed.
- **Fight Fire with Fire:** later.

### 7. Other threat types (after step 5)
- full-body texture (AdvTexture code);
- small, low-contrast scattered patches (LDAP style);
- APRICOT as a false-alarm set;
- a physical tier (REAP's relighting method) much later.

### 8. YOLO26 checks (NUC; any time, cheap)
- one-to-one head loss on raw scores;
- one loss over both heads with box matching;
- a full-image attack as an upper bound;
- a feature loss inside the person box (LQA);
- Varela's validation gate;
- a cross-model transfer matrix;
- record Colab's library versions.

### 9. Reading gaps (Colin, about 15 minutes)
Five notes are abstract-only because no free copy was reachable. Opening them through the CSUSM library would upgrade those notes:
- **QAQ (2026):** most relevant, because it's closest to the YOLO26 question;
- APE (ACM MM 2022);
- Bunzel 2023 (high-entropy regions);
- Bunzel 2024 (signals);
- RAPTOR (2026).

## Order and effort

| Step | Where | Effort | Waits on |
|---|---|---|---|
| 1 Test bench (INRIA, size bins, false boxes) | NUC | S–M | nothing |
| 2 Published-patch calibration | NUC | S | 1 (INRIA half) |
| 3 Per-image adaptive patch attack | NUC | M–L | 1 |
| 4 Universal patch | Colab + small code changes | M | code changes only |
| 5 Defenses, wave 1 | NUC | M (S each) | 3 |
| 6 Defenses, wave 2 | Colab | L | 3, 5 |
| 7 Other threat types | NUC/Colab | M | 5 |
| 8 YOLO26 checks | NUC | S | nothing |
| 9 Reading gaps | Colin | XS | nothing |

Steps 1, 4's code changes, 8 and 9 can all start now. Step 3 is the one that unlocks the defense work.

## What's untested in this plan
- The INRIA download source hasn't been tried.
- The `adaptive_patch` plugin, INRIA prep script and size-bin reporting don't exist yet.
- Only the step 2 command was checked (`--dry-run`).
- CPU timings for per-image patch attacks are estimates. Measure them on 10 images before planning full runs.
