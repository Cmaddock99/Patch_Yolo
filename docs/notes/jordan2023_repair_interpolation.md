# Paper Review: REPAIR (Jordan et al. 2023) — averaged networks lose activation variance when the endpoints are only partly correlated; rescaling each channel back to the interpolated endpoint statistics repairs it

## Citation
- Title: REPAIR: REnormalizing Permuted Activations for Interpolation Repair
- Authors: Keller Jordan, Hanie Sedghi, Olga Saukh, Rahim Entezari, Behnam Neyshabur
- Venue: the PDF I read (arXiv v3, 25 Sep 2023) carries no conference header in the extracted text. The project brief says ICLR 2023; I could not confirm that from the text, so treat the venue as unverified.
- arXiv 2211.08403
- Code: https://github.com/KellerJordan/REPAIR

## Problem
Linear interpolation between two independently trained networks, even after matching (permuting) their neurons, has a large loss barrier for deep standard networks (BatchNorm ResNets, VGG). The paper asks why alignment alone is not enough and tests the Entezari et al. (2021) conjecture that permutation-aligned SGD solutions have no barrier.

## Method
- Diagnosis, "variance collapse": the variance of hidden-unit activations in the interpolated network shrinks with depth. In Fig 2 and Fig 1 (left) it is measured per layer as v / ((v1+v2)/2), the summed neuron variance of the interpolated net over the mean of the two endpoints.
- Why (Sec 3.2): a first-layer preactivation in the blend is X = (1-a)X1 + aX2. At a=0.5, Var(X) = (0.5 + 0.5*corr(X1,X2)) * Var(X1) when std(X1) is about std(X2). With the paper's typical correlation of aligned units of about 0.4, Var(X) = 0.7 Var(X1), a 30% drop that "intuitively" compounds with depth. The paper says this cannot be rigorously extended beyond the first layer. General form (Eq. 5): Var(X) = (1-a)^2 Var(X1) + a^2 Var(X2) + 2a(1-a) Cov(X1,X2).
- REPAIR: pick channels (every conv preactivation; for ResNets also each residual-block output) and give each an affine rescale-and-shift so that mean = (1-a)E[X1] + aE[X2] and std = (1-a)std(X1) + a std(X2) (Eq. 3, 4).
  - Closed-form approximate variant (Sec 4.1): exact only for first-layer units; works for deep MLPs but was insufficient for ResNet50/ImageNet.
  - Forward-pass exact variant (Sec 4.2, used throughout): wrap each target module with a BatchNorm in train mode set to the target affine parameters, pass about 5,000 training examples through the blend (original BN layers frozen), then freeze and optionally fuse the added BN into the conv.
- Key link to our BN re-measuring (Sec 5.2): "for architectures which contain BatchNorm after every convolutional layer, applying REPAIR only to convolutional layer outputs is mathematically equivalent to resetting the BatchNorm statistics of the network" (Izmailov et al. 2018 did this for averaged networks).
- Pre-REPAIR step: neurons of endpoint B are permuted to maximize correlation with A (Li et al. 2015, Hungarian algorithm).

## Experimental Setup
- Architectures and data: MLPs on MNIST, FashionMNIST, SVHN, CIFAR-10; ResNet20 (BatchNorm, LayerNorm, Fixup) on CIFAR-10; VGG11 to 19 on CIFAR-10; ResNet18 on CIFAR-10; ResNet18, ResNet50, double-width ResNet50 on ImageNet; split-data CIFAR-100.
- Endpoints: independent SGD trainings from different random starts (not fine-tunes of a shared model), plus alignment.
- Training hyperparameters in Appendix Table 1 (e.g. ResNet50/ImageNet 300 epochs, lr 0.5, batch 512).

## Results
| Setting | Number | Source |
|---|---|---|
| Barrier reduction, ResNet50 / ImageNet | 74% (76% to 20%) | Abstract, Fig 1 middle |
| Barrier reduction, ResNet18 / CIFAR-10 | 90%; barrier 16% to 1.5% | Abstract, Sec 6 |
| ResNet18/CIFAR-10 midpoint accuracy: before 66.0%, after 94.1%; endpoints 95.5% | Sec 4.2, Fig 3 |
| ResNet50/ImageNet midpoint: below 1% before; conv-only REPAIR 53.2%; full REPAIR (plus residual outputs) 56.5% | Fig 5, Sec 5.2 |
| ResNet18 ImageNet midpoint 41.1%; double-width ResNet50 64.2% | Sec 5.2 |
| Barrier after REPAIR on ImageNet: ResNet50 20.1% test error, double-width 12.9% | Sec 5.2 |
| ResNet20-8x CIFAR-10 midpoint: BatchNorm 32.3% to 94.4%; LayerNorm 90.3% to 93.2% | Sec 5.1 |
| ResNet20 midpoint 34.7% (BN) / 88.4% (LN) before; 92.0% for both after | Fig 4 caption |
| Split-data CIFAR-100, best interpolated test loss: REPAIR 1.30 vs 1.73 (Ainsworth et al.) at alpha = 0.3 | Sec 5.4 |
- Variance of final layers decays by more than 10x for VGG/ResNet50 (Sec 3.1).
- Barrier falls with width; with VGG depth, barrier grows without REPAIR and is flat with it (Fig 6).
- A baseline of a single logit-bias correction (Fig 13 caption, green) beat the merged model in the split-data experiment, so the "constructive merge" gain is relative to the endpoints, not to the best simple baseline.
- Appendix Fig 14: REPAIR helps near the endpoints; alignment is needed near the midpoint; both needed for a high midpoint.

## Adaptive-Attack Evaluation
None. No adversarial threat model, no robustness measurement.

## Cost
- A forward pass of about 5,000 training examples through the endpoints (statistics) and the blend (calibration), per value of a. No gradient training. The closed-form variant needs only endpoint forward passes, then any a is free.
- Inference: unchanged; after BN fusion the net is the original architecture.
- Alignment (Hungarian per layer) is a separate cost, only relevant for independent endpoints.

## Relevance to the Project
- The mechanism does not match our case. Variance collapse comes from partial correlation of aligned units across endpoints (corr about 0.4 in their typical case). Our endpoints are YOLO26n and a fine-tune that moved conv weights by only 1.35% relative L2, so the same unit has a near-identical function in both and corr(X1,X2) should be near 1. By Eq. 5 with corr near 1 and similar std, Var(X) is nearly Var(X1): essentially no collapse. The paper's own Fig 4 / Sec 5.1 and Sec 3 give no case of near-identical endpoints. The measurement to confirm this is cheap: per-layer v / ((v1+v2)/2) on the blend (the Fig 1 statistic) at a=0.4. If that ratio is about 1, REPAIR has nothing to fix, which is what our data suggest.
- BN re-measuring is mathematically what conv-only REPAIR does for BN nets (Sec 5.2), but with one difference worth noting: REPAIR in the paper sets targets by interpolating endpoint statistics (Eq. 3, 4) and does so in the forward-pass variant via added affine parameters, while an ordinary BN reset sets running stats to whatever the blend produces on the calibration data. For near-identical endpoints these should be close.
- Why re-measuring made our blends slightly worse (a=0.4: COCO -1.2 vs -0.5; a=0.2: -0.9 vs +0.0): the paper does not address fine-tuned endpoints from a shared start, so this is our inference, not a finding. Plausible reasons consistent with the paper's logic: (1) there was no variance collapse to repair, so the reset can only add noise from the estimating sample (2,577 images; the paper uses about 5,000); (2) our re-measure used clean training photos only, while the hardened endpoint's running stats were accumulated during adversarial fine-tuning on patched inputs mixed with clean; the plain blend of running stats is a mixture of both and re-measuring on clean images discards that mixture, shifting the hardened half's features off the distribution the hardened weights were trained for; (3) BN in train-mode accumulation on a different data subset than COCO's test distribution (2,577 COCO person photos vs the evaluation set) adds estimator variance. None of these three is tested in the paper. A direct test: compare per-layer BN stats of the plain blend with the re-measured blend and check where they differ.
- Recommendation on a: REPAIR gives no formula for a. Because the endpoints are not independent, the "barrier" framing (loss rising between the endpoints) is the wrong lens; our curve shows a smooth monotone trade, no barrier.
- Per-layer a: not in the paper. REPAIR's channel-wise affine correction is per channel, but it corrects statistics, not the blend coefficient. A per-layer a is a separate idea.
- Re-attack design: no change. Do not apply REPAIR/BN reset before the adaptive re-attack, as it did not help; attack the plain a=0.4 blend with its blended running stats. Fix the BN mode explicitly when training the patch (eval mode with the blended running stats), since a patch trained under train-mode BN statistics could see different statistics.

## Bad Triangle Plugin Fit
- A layer-wise "variance ratio" probe: for the blend at each a, compute per-BN-layer activation variance ratio v / ((v1+v2)/2) on a few hundred clean images. Use it to confirm no collapse and to find layers where the ratio drifts, which would be candidates for a per-layer a. CPU-feasible.
- A "BN stats diff" report between plain-blend and re-measured stats per layer.
- Do not implement alignment or full REPAIR.

## Open Questions
- Is corr(X1,X2) between YOLO26n and fortify_v3_lo near 1 in every layer, or does it fall in the deep layers or the head? A local drop would show where variance collapses, if anywhere.
- Is the clean cost mainly in a few layers? The paper does not decompose, but the variance probe plus per-layer swap tests could.
- Does the paper's closed-form rescaling (Eq. 3, 4) change anything for a=0.4 when applied to the blend with target statistics taken from the endpoints rather than re-measured? Cheap to try; the paper suggests the exact variant is needed for deeper nets, so the closed form may be insufficient.
- Does the paper's LayerNorm remark (test-time normalization stops variance reductions from compounding; BN is just an affine layer at test time) carry over to the YOLO head? Not tested.

## Evidence Confidence
pdf_verified. Read the full 21-page text including appendix and figure captions. Did NOT see the figure images themselves (read captions and text only). Venue not confirmed from the text.
