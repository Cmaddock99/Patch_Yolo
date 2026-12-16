# Paper Review: QAQ — attacking the decoder's output object queries (content vs class prototypes, position preserved)

## Citation
Haonan Zheng*, Dongting Xie*, Jun Huang (Alibaba Group; Yunnan University). "QAQ: Query-based Attack for Query-based Object Detection" (Crossref title; the PDF header reads "...Object Detectors"). Proceedings of the 34th ACM International Conference on Multimedia (MM '26), Rio de Janeiro, Nov 10-14 2026, pp. 15607-15615. doi:10.1145/3767308.3836471. Licensed CC BY 4.0 (open access per Crossref/OpenAlex).
Code: none found (web search, no GitHub hit).

**Access note:** The ACM PDF is behind a Cloudflare bot check. curl, curl_cffi (Chrome impersonation), Wayback (no snapshot; Save Page Now returned 520), and the browser tools (no CDP endpoint running) all failed. web_extract returned only page 1 (title, authors, abstract, CCS concepts, keywords "Detect Transformer; Write-box Attack; Adversarial Transferability", and a partial Fig. 1 caption). **Everything below beyond that is from the abstract only. No numbers, tables, losses, budgets or datasets were read.**

## Problem
(From abstract.) Prior robustness work targets classifiers or CNN detectors, where heads read visual features directly, so attacks perturb feature extraction. In query-based (DETR-style) detectors, features are only "queryable items"; information is decoded by iterative refinement of object queries. The authors argue the end-to-end paradigm introduces extra vulnerabilities and propose to attack the output queries directly.

## Method (loss, targets, budget)
(From abstract; no equations seen.)
- Attack target: the **content** and **positional** information embedded in the decoder's output queries.
- False negatives (vanishing): disrupt the alignment between a query's content representation and the **class prototypes** (i.e., the classifier weight vectors / text embeddings).
- False positives: construct malicious content-prototype alignments.
- **Preserve positional representations** so fabricated objects appear at controllable, plausible locations ("conform to the prior distribution").
- Keywords state white-box ("Write-box") attack; abstract claims orthogonality to transfer-boosting methods.
- Budget, norm, iterations: unknown (not read).
- Fig. 1 caption (page 1): encoder self-attention maps before and after a "vanishing attack".

## Experimental Setup
Unknown beyond the abstract: applied to "unimodal detectors" and a "text-guided multimodal open-set detector" (likely Grounding DINO, but not confirmed from text).

## Results
Not read. Abstract claims only that the attack "successfully achieves the intended adversarial detection results" and combines with existing transfer strategies to improve cross-model transferability. No numbers available.

## Defense Evaluation
Unknown.

## Cost
Unknown; presumably per-image white-box optimization.

## Relevance to the Project (YOLOv8/YOLO11/YOLO26)
- Conceptually the most relevant to our one2one question: QAQ's thesis is that for set-prediction detectors you should attack the **final per-prediction embedding against the class prototype**, not the features or the output scores.
- YOLO26 analogue: the one2one head's last hidden feature at each grid cell (input to the final 1×1 class conv) is the "query content"; the class conv weight row for "person" is the "class prototype". A vanishing loss = minimize cosine similarity (or dot product) between each candidate cell's pre-classifier embedding and the person weight vector, for the top-k cells the end-to-end selector would keep — while leaving the box branch alone. This attacks the alignment directly, avoiding sigmoid saturation and score-threshold effects.
- "Preserve position" idea maps to: do not let the attack just shift where the one2one head fires (top-k selection can hop to a neighbouring cell that still scores high); penalize all cells inside the person box, not only the current argmax.
- Caveat: this mapping is my inference from the abstract, not the paper's method.

## Ideas to Try on YOLO26
1. **Prototype-misalignment loss (CPU check):** register a hook on the input of the final class conv in the one2one branch (pre-detach copy, as in our current attack). For all cells whose centre lies inside a person GT box, loss = mean cos(e_cell, W_person) (or raw dot product + bias, i.e., the logit). 10-step PGD ε=8/255 on 20 images; compare to the current score-based loss.
2. **Cell-hopping diagnostic:** during our existing patch attack, log which grid cell holds the max one2one person score each iteration. If the max hops between cells instead of falling, we need an all-in-box loss (idea 1) rather than a max-score loss.
3. **Top-k-aware loss:** YOLO26's NMS-free postprocess keeps the top-k scores; target a soft top-k (e.g., log-sum-exp of person logits in the box) so every potential survivor is suppressed.
4. **Fetch the full paper** (open CC BY — try from a normal browser session) to get the actual loss, budgets and detectors before investing Colab time.

## Open Questions
- What exactly are the losses, norms, budgets, victims (DETR/Deformable/DINO/Grounding DINO?), and numbers?
- Do they compare robustness of query-based vs CNN+NMS detectors?
- Any defenses or physical/patch variants?

## Evidence Confidence
abstract_only (abstract + page-1 front matter via web_extract of the ACM PDF; full text blocked). Read 2026-11-21.
