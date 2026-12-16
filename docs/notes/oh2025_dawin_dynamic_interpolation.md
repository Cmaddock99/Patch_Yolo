# Paper Review: DaWin (Oh et al. 2025) — per-sample interpolation weight from the entropy of the two endpoint models; training-free, but needs both endpoints' forward passes plus a merged-model pass

## Citation
- Title: DaWin: Training-free Dynamic Weight Interpolation for Robust Adaptation
- Authors: Changdae Oh, Yixuan Li, Kyungwoo Song, Sangdoo Yun, Dongyoon Han (UW-Madison, Yonsei, NAVER AI Lab)
- Venue: ICLR 2025 ("Published as a conference paper at ICLR 2025" in the PDF header)
- arXiv 2410.03782 (v4, 29 May 2025)
- Code: the abstract says "Here is our code"; the URL is a hyperlink I could not recover from the extracted text. Not verified.

## Problem
Static interpolation (1-a)*theta_0 + a*theta_1 (WiSE-FT, soups) uses one a for every input. The authors argue that the best a differs per input and want per-input a(x) without training a router.

## Method
- Pilot (Sec 2.2, Table 1): an oracle that uses ground-truth labels, a(x) = exp(-CE(f1(x),y)) / (exp(-CE(f0(x),y)) + exp(-CE(f1(x),y))), is an upper bound. Per-sample oracle beats per-domain oracle beats WiSE-FT.
- DaWin (Eq. 1): label-free replacement, a(x) = exp(-H(f(x;theta_1))) / (exp(-H(f(x;theta_0))) + exp(-H(f(x;theta_1)))), H = entropy of the output distribution. Lower entropy = more weight. No hyperparameter. Outputs are temperature-calibrated on an ID validation set by default.
- Optional per-domain offset (Eq. 2, Appendix A.1) uses mean and std of entropy over the whole test domain. This is on by default and needs the whole test set at once (transductive).
- Efficiency step (Sec 3.3): compute a(x_i) for all N test samples, fit a Beta mixture with K components by EM (about 30 s for 50K samples), assign each sample to a component, and use the component mean as its coefficient. Then only K merged models are needed instead of N. K = 3, 5, 2 for ViT-B/32, B/16, L/14 (K = 1 in multi-task).
- Multi-model case: task-vector form theta_0 + 0.3 * sum_j a_j(x) * tau_j.
- Analysis (Sec 6, Lemma 6.1): if correct models have lower entropy than incorrect ones, they get a total weight of at least 1/M. This depends on the entropy-dominance assumption. Sec 3.2 also states an "entropy valley" hypothesis, checked empirically (Fig 6, Fig H), not proven.

## Experimental Setup
- CLIP ViT-B/32, B/16, L/14, zero-shot (theta_0) and fine-tuned on ImageNet (theta_1, checkpoints from Jang et al. 2024); evaluated on ImageNet plus V2, R, A, Sketch, ObjectNet. Multi-task: 8 datasets (SUN397, Cars, RESISC45, EuroSAT, SVHN, GTSRB, MNIST, DTD) with 8 task experts.
- Baselines: WiSE-FT (alpha grid 0.1..0.9 on ID validation), uniform and greedy soup, Model Stock, output ensemble, LP-FT, FLYP, CaRot, Lipsum-FT, CAR-FT, task arithmetic, TIES, AdaMerging, Pareto merging.
- All evaluation is classification accuracy on natural shift. No detector, no adversarial inputs.

## Results
| Setting | Number | Source |
|---|---|---|
| ViT-B/32 oracle per-sample interp. vs WiSE-FT, ID / OOD avg | 83.4 / 60.6 vs 79.1 / 51.0 | Table 1 (oracle uses labels) |
| ViT-B/32 DaWin vs WiSE-FT, ID / OOD avg | 78.70 / 54.36 vs 79.14 / 51.02 | Table 2 |
| Same, uniform soup / greedy soup (48 models) ID / OOD | 79.76 / 52.08 and 80.42 / 50.83 | Table 2 |
| ViT-B/32 FT only / ZS only, ID / OOD | 78.35 / 47.08 and 63.35 / 48.48 | Table 2 |
| ViT-B/16 DaWin ID / OOD vs WiSE-FT | 83.4 / 66.9 vs 83.5 / 64.2 | Table 3 |
| ViT-L/14 DaWin ID / OOD vs WiSE-FT | 86.9 / 76.0 vs 87.3 / 73.2 | Table 4 |
| Per-sample selection (DCS) / output ensemble (DOE) / DaWin, B/32 OOD | 52.87 / 52.71 / 54.41 | Table 5 |
| Multi-task avg over 8 tasks: DaWin vs AdaMerging++ / Pareto merging | 86.3 vs 80.9 / 84.8 | Table 6 |
| Temperature scaling ablation, DaWin ID / OOD: default 78.7 / 54.4, "bad calibration" 76.6 / 54.0 | Table E |
| Alternative coefficient rules: confidence ratio 77.5 / 54.2, max-logit ratio 75.9 / 52.9 (ID/OOD); entropy ratio 78.7 / 54.4 | Table D |
| Cost, B/32 on A100: WiSE-FT 1040 s, DaWin 1802 s, DaWin parallel 1341 s total; FLOPs/sample 4.4139 vs 13.2452 vs 8.8313; peak memory 454 vs 1338 MB | Table F (units as printed) |
- DaWin lowers ID accuracy slightly relative to WiSE-FT (78.7 vs 79.14 on B/32) and raises OOD by about 3.3 points; the gain is mostly OOD.
- Entropy-vs-cross-entropy correlation is strong except when both models are wrong (Fig 2). On ImageNet-A, correlation is weak (Appendix text).
- Table G: with non-expert models in the pool, DaWin's score does not degrade as static methods do.

## Adaptive-Attack Evaluation
None. The paper has no adversarial threat model. The text matches for "adversarial" only cite ImageNet-A ("natural adversarial examples"). Nothing is said about an attacker who knows the entropy rule.

## Cost
- Training: none beyond the two endpoints.
- Inference per input: one forward pass through each endpoint to get entropies (2 passes), then a pass through a merged model with that sample's coefficient. Table F: 3x FLOPs (13.2452 vs 4.4139 for WiSE-FT) and about 3x peak memory (1338 vs 454 MB).
- Mixture modeling reduces the number of distinct merged models to K, but the version in the paper fits the mixture on all N test samples first (offline, batch), and the domain offset also needs the whole test set. An online per-image version would need fixed pre-fitted clusters; the paper does not evaluate that.
- Parallel variant needs multiple GPUs.

## Relevance to the Project
- Fit to our setup is partial. DaWin interpolates between a zero-shot pre-trained model and a fine-tune; its score is entropy of a class distribution. We interpolate between YOLO26n and a hardened fine-tune, both are detectors with a one-to-one head, and there is no class-entropy over a single softmax. We would need a detection-level surrogate (for example the max person score or the sum of top scores of each model). The paper gives no guidance for detectors.
- Would it give a better clean/robust trade-off than one fixed a? In the paper it does, for natural shift: OOD +3.3 points at about -0.4 ID (ViT-B/32 vs WiSE-FT, Table 2). Why that might transfer: on clean images both of our models are confident, on patched images YOLO26n's confidence collapses (patch hides the person) while the hardened model keeps it. A rule that favors the lower-entropy (more confident) model would push toward the hardened side exactly when a patch is present, and toward YOLO26n (or any) when clean. This is our inference, not tested in the paper, and for a hiding patch "lower confidence = hidden" looks like the same signal the patch was trained to manipulate.
- Adaptive attacker: the whole pipeline is a fixed function of the input: entropies of two models, a(x), a merged model. It is differentiable end to end in principle (entropy, softmax ratio, weight interpolation are all differentiable; with the mixture step, a(x) is replaced by a cluster mean, which is a hard assignment and is not differentiable, but an attacker can use a straight-through or BPDA-style approximation, or simply optimize against each candidate cluster model). The paper does not discuss this. Concretely, an attacker can (i) attack the two endpoints jointly so both entropies look like the benign case, or (ii) push a(x) toward YOLO26n (the weak endpoint) by making the hardened model look uncertain, then hide the person from the YOLO26n-dominated merge. The weak endpoint is also the less-robust one, so dynamic a gives an attacker an extra target (the gate) that a fixed a does not. Therefore a dynamic a must be re-attacked adaptively before any robustness number is trusted. At least the attack surface is bigger than for the fixed blend.
- Inference cost: our deployment is a nano detector; 3x FLOPs and memory (Table F ratio) removes the point of a small model. For the research question (is the trade-off better?) cost is irrelevant; for a product it matters.
- Picking a: the paper replaces the grid-searched a with a rule; it does not tell us what fixed a to pick. WiSE-FT in the paper picks a by ID validation grid search (Table 2 note). For us that is the practice-set sweep we already did.
- Per-layer a: not in this paper.
- BatchNorm: not mentioned (search for batch norm: no match). ViT backbones have LayerNorm, so no BN statistics issue arose. No evidence on how BN affects dynamic blends. Note also that our BN running stats are per-endpoint; a per-sample merged model would blend them too, with no per-sample re-estimation possible.
- Re-attack design: keep the a=0.4 static blend as the main target (white-box, patch trained on the blend). A secondary experiment: a gate-aware attack on a dynamic a(x), only if we decide to ship dynamic blending.

## Bad Triangle Plugin Fit
- A "gate score" diagnostic: for each image compute YOLO26n and hardened max-person-score, plus a candidate a(x), and log how a(x) behaves on clean, patched-non-adaptive, and patched-adaptive images. Cheap, CPU-feasible on practice sets, and tells us whether a gate would even separate patched from clean images before building anything.
- Do not build the K-cluster merged-model machinery until the diagnostic is positive.

## Open Questions
- What is the right per-image uncertainty for a detector with a one-to-one head (max score? entropy over top-k? Not defined in the paper)?
- Does a patch-trained attacker defeat the gate? The paper cannot say; it tests natural shift only.
- Does K-cluster quantization survive a streaming setting where the mixture cannot be fit on the whole test set?
- Is the per-domain offset (needs the full test set) responsible for part of the reported gain? Table A, which I did not read in detail, compares with and without it.
- Does dynamic a beat the best fixed a at equal compute? The comparison in the paper is against WiSE-FT at one forward pass, so DaWin spends 3x FLOPs; an output-space ensemble at similar cost is the fair baseline and Table 5 shows DOE close to DaWin on OOD (52.71 vs 54.41).

## Evidence Confidence
pdf_verified for the main text (Sections 1 to 7), Tables 1 to 6, and the appendix sections on algorithm, Table D to G, and the proof. Did NOT read: Table A to C, Appendix A.2 setup details, Fig F/G/H, most of A.3. Code URL not recovered. Some Table 2 and 3 values come from garbled two-column extraction; only numbers I could align unambiguously are quoted.
