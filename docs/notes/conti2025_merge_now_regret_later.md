# Paper Review: Merge Now, Regret Later: The Hidden Cost of Model Merging Is Adversarial Transferability

## Citation
- Title: Merge Now, Regret Later: The Hidden Cost of Model Merging Is Adversarial Transferability
- Authors: Mauro Conti, Ankit Gangwal, Aaryan Ajay Sharma
- Venue/year: NOT STATED
- arXiv: 2509.23689v2
- Code: https://github.com/aaryanajaysharma/merge-now-regret-later

## Problem
- Threat model: Black-box transfer attack. The adversary knows the owner used MM, knows the architecture of the merged model, and has access to a surrogate model (either the PTM or one of the fine-tuned models used in merging). The adversary crafts ℓ∞-norm-constrained adversarial examples on the surrogate and transfers them to the merged target model without access to its parameters or gradients.
- Attacks used: FGSM, I-FGSM, PGD, NI-FGSM, TI-FGSM, Square Attack
- Models: CLIP with ViT-32/B backbone (main), CLIP with ResNet-50 backbone (§7.4); merged models via WA, TA, TM, AM, each with and without RS
- Datasets: Cars, MNIST, EuroSAT, GTSRB, SVHN, RESISC45, DTD

## Method
- Studies the effect of eight MM methods (WA, TA, TM, AM, each with and without Representation Surgery) on the transferability of adversarial examples across seven datasets and six attack methods, sweeping over 336 distinct attack settings.
- Defines a transfer rate matrix measuring the conditional probability that a transfer attack changes the target model's prediction given it changed the surrogate's prediction, and computes mean transfer rates across targets.
- Tests three hypotheses via paired statistical tests (Wilcoxon signed-rank and Student's t-test with BH correction): (1) stronger MM methods increase transferability, (2) mitigating representation bias influences transferability, (3) WA is the most vulnerable despite being the weakest MM method.
- Training needed: No additional training for the attack; MM methods operate on pre-trained and fine-tuned models without access to task-specific training data. RS requires learning task-specific adapters on unlabeled test data.

## Experimental Setup
- Backbone: CLIP model with ViT-32/B (main experiments); CLIP with ResNet-50 in §7.4.
- Hardware: NVIDIA DGX A100 machine using PyTorch framework with Adam optimizer.
- Test data split into two disjoint halves: one half for evaluating merged models, the other for generating adversarial examples.
- Metric: Attack Success Rate (ASR) based on prediction change (no constraint that clean samples must be correctly classified).

## Results
| Setting | Number | Source |
|---|---|---|
| Overall average transfer rate (NI-FGSM) | 81.13% | Sec 5 |
| Mean transfer rate, surrogate = PTM (NI-FGSM) | 66.52% | Sec 5 |
| Mean transfer rate, surrogate = fine-tuned model (NI-FGSM) | 95.74% | Sec 5 |
| H1: AM vs TA effect size (without RS) | r=0.766 | Table 2 |
| H1: AM vs TM effect size (without RS) | r=0.248 | Table 2 |
| H1: AM+RS vs TA+RS effect size (with RS) | r=0.817 | Table 2 |
| H1: AM+RS vs TM+RS effect size (with RS) | r=0.275 | Table 2 |
| H2a: all attacks, PTM surrogate, effect size | r=0.805 | Table 3 |
| H2b: all attacks, FT surrogate, effect size | r=0.340 | Table 4 |
| H2b: significant attacks only (excl. FGSM, TI-FGSM), FT surrogate | r=0.660 | Table 4 |
| H3: WA vs TA effect size (without RS) | r=0.810 | Table 5 |
| H3: WA vs TM effect size (without RS) | r=0.710 | Table 5 |
| H3: WA vs AM effect size (without RS) | r=0.444 | Table 5 |
| H3: WA+RS vs TA+RS effect size (with RS) | r=0.821 | Table 5 |
| H3: WA+RS vs TM+RS effect size (with RS) | r=0.740 | Table 5 |
| H3: WA+RS vs AM+RS effect size (with RS) | r=0.585 | Table 5 |

## Adaptive-Attack Evaluation
- Adaptive attack run: NO
- What was done: The paper evaluates transfer attacks using surrogate models (PTM or fine-tuned model) against merged models; no attack is specifically designed to defeat a particular MM defense.

## Cost
- Training cost: NOT STATED
- Inference cost / speed: NOT STATED
- Clean accuracy change: NOT STATED

## Quotes (copied by Qwen, verified against the source text)
1. "Since the overall average \overline{R}_{\gamma}^{t,\,s} is 81.13\% , we claim the following:"
2. "Model Merging Cannot Defend Against Transfer Attacks. Therefore, an adversary can launch a transfer attack on an MLaaS employing a merged model with over \mathit{80\%} transfer rate on average."
3. "Despite being the weakest MM method, WA increases the threat of transfer attack the most."
4. "Mitigating representation bias can only defend against weaker attacks (e.g., attacks employing a weaker surrogate f_{\bm{\theta}_{0}} , or employing a weaker attack method, such as FGSM)."
5. "Employing a stronger MM method such as AM, in expectation of performance gains, would inadvertently also increase the threat of transfer attack to a large extent."

## Relevance to the Project (Hermes)
- The only paper here that attacks merged models, and its answer is bad for merging: examples made on a fine-tuned ingredient model transfer to the merged model 95.74% of the time on average (pre-trained base as the attacker's model: 66.52%; Sec 5). Plain weight averaging, which is what `b40` / `w30_b80` are, raised the transfer threat the most.
- The fit to our setup is limited: CLIP classifiers merged across different tasks, L-inf attacks, no robustness-blending and no patches. In our case the attacker's most likely model is the public stock YOLO26n (the "base" ingredient), and our results already show the blends cut r3_20k's damage, so their 66.52% is the closer comparison, not 95.74%.
- On prior work that attacks blended ("souped") models: the closest published evidence, plus why it doesn't settle our case.

## Bad Triangle Plugin Fit
- Kind: evaluation method (transfer attack from one blend ingredient).
- Effort: S. AP `universal_patch.py --weights <fortify_v3_lo or kd_v1_w30 last.pt>` already attacks any detector file; score the resulting patch on `b40` / `w30_b80` with the usual YBT chain. Needs its own rule and Colin's OK.
- CPU ok? training on Colab; scoring on the NUC.

## Open Questions
- Our threat model's missing case: a patch trained on `fortify_v3_lo` or `kd_v1_w30` alone (the hardened ingredient), then transferred to the blend. Their result predicts that this is the blend's weak spot.

## Evidence Confidence
pdf_verified (arXiv HTML v2, text cut at 60k characters, so appendix sections are unread). Facts pulled by Qwen, checked by Hermes: 5/5 quotes and 16/16 result numbers found in the source. Read 2026-12-18.
