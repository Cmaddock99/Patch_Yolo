# New candidates to screen (2026 refresh)

Added: 2026-11-17, from a quick web search during the pre-run audit.
Status: **candidate**. None of these are verified yet. Screen each one against the
source before promoting it to `docs/research/verified_sources.md`.

| Priority | Paper | Link | Repo question | Why |
|---|---|---|---|---|
| 1 | Varela (2026), "Gradient Descent on the Picture: The White-Box Attack Surface of a Real-Time Object Detector: YOLO26 Under White-Box Access", Part I of III (Psypher Labs, Sept 2026) | https://christian-varela.com/p1-threat-map.pdf | `yolo26_architecture_mismatch` | States that ultralytics `Detect.forward` detaches the one2one (NMS-free) branch in training mode, so a naive white-box attack optimizes nothing. That matches our 16.3% YOLO26n result. Reports about 0.93 suppression through the one2one head once the gradient path is validated (yolo26n.pt, ultralytics 8.4.144). Self-published, so verify the claims and check the code. Parts II and III cover verification and defense. |
| 2 | TriPatch: Transferable Physical-World Adversarial Patches Against Pedestrian Detection Models (Apr 2026) | https://arxiv.org/abs/2604.22552 | `cross_yolo_transfer`, `physical_robustness` | Triplet loss (confidence + box offset + NMS disruption) plus appearance consistency, for transfer across detectors |
| 3 | Budget-Aware Adaptive Adversarial Patches for Black-Box Object Detection (PatchBandit, Jun 2026) | https://arxiv.org/abs/2606.18318 | `physical_robustness` | Query-efficient black-box patches, with a strict plain-image suppression test and EOT reported separately. Code is public. |
| 4 | Higher-Order Adversarial Patches for Real-Time Object Detectors (Jan 2026) | https://arxiv.org/abs/2601.04991 | defend/fortify | Repeated patch vs. adversarial-training cycles on YOLOv10. Relevant to the YOLO-Bad-Triangle fortify loop. |
| 5 | TrackFlood: Relocating Latency Attacks from NMS-Free Detectors to Real-Time Trackers (Sept 2026) | https://arxiv.org/abs/2609.33948 | `yolo26_architecture_mismatch` (adjacent) | White-box attack through YOLOv10/YOLO26/RT-DETR into the tracker. A latency attack rather than suppression, so lower priority. |

## From Google Scholar alerts (May–Nov 2026)

Screened 2026-11-17: 152 downloaded PDFs plus 133 titles that weren't downloaded. Of those, 15 PDFs are relevant here; the rest are mostly LLM/prompt injection, cyber risk, and malware/NIDS papers.
Local copies (not tracked in git): `research/data/harguess_inbox/`.

### Tier 1: directly useful

| Paper | Repo question | What's in it |
|---|---|---|
| AdvTiles: Physical Adversarial Camouflage Clothing against Person Detectors via Learnable Tiles (arXiv 2608.06801, Aug 2026) | `cross_yolo_transfer`, `yolo26_architecture_mismatch` | Person-detector camouflage evaluated on YOLOv5/v8/v13/**YOLO26**, plus DETR variants. A texture optimized on YOLOv8 transfers to **YOLO26 at 63.2% ASR** (our v8n patch → v26n is 14.0%). A full-body texture, not a small patch, so not a like-for-like comparison. |
| AntiStyler: Defending Object Detection Models Against Adversarial Patch Attacks Using Style Removal (Jun 2026) | defend | Training-free, attack-agnostic patch masking. Tested on YOLO11 with COCO/INRIA/APRICOT, +8–15 mAP under attack, 10–12 FPS. Code: github.com/IdanYankelev/AntiStyler. A candidate defense plugin for YOLO-Bad-Triangle. |
| Bayer, "A Note on Image Resolution in Adversarial Patch Attacks and Defenses" (Fraunhofer IOSB proceedings, 2026) | `physical_robustness` | Same author as the bayer2024 seed. YOLOv10n on COCO-Person at 96–640 px: AP falls to about 0.07 under a 75%-size patch, and adversarial training is evaluated per resolution. Relevant to our eval resolution choices. |
| PatchGuard-Freq: Zero-Overhead Adversarial Patch Defense via Frequency Detection and Data-Driven Robustness (MDPI, Sept 2026) | defend | Frequency-domain patch detection plus adversarial fine-tuning on YOLOv8n, adding no inference modules. AUC 1.0 detection on stop-sign/LISA. A traffic-sign domain, but the same detector family as ours. |
| Cross-Architecture Transferability of Adversarial Patches: A Large-Scale ImageNet Study (IEEE Access, Oct 2026) | `cross_yolo_transfer` | 12 backbones (CNN, transformer, hybrid), 9 patch sizes. White-box vulnerability correlates with producing transferable patches; CNNs are the best sources, and ConvNeXt is nearly robust. Fits the bayer2024 weak-source finding. Classifiers, not detectors. |
| Budget-Aware Adaptive Adversarial Patches for Black-Box Object Detection (PatchBandit, Jun 2026) | `physical_robustness` | Same as priority 3 above, now with the PDF. |
| Corrupting Attention: Evasion-Based Adversarial Attacks on Encoder Attention in Detection Transformers (arXiv 2608.06674, Aug 2026) | `yolo26_architecture_mismatch` | Attacks DETR encoder attention directly: DETR-R50 COCO mAP goes from 42.1 to 0.97. A loss-design idea for end-to-end detectors. |
| Attack Anything: Blind DNNs via Universal Background Adversarial Attack (Lian et al., arXiv 2409.00029v3) | `cross_yolo_transfer` | Background-only attack that transfers across YOLOv5/v8 and others. Code: github.com/JiaweiLian/Attack_Anything |

### Tier 2: adjacent (physical attacks on other targets, detector defenses)

- VFACamou: View-Fused Adversarial Camouflage (UAV view, YOLOv8/v9)
- Digital-to-Physical Transfer of Adversarial Patches for Aerial Vehicle Detection
- Towards Physical Domain Adversarial Attacks Against License Plate Detectors (EOT plus a differentiable print-and-scan simulator, YOLOv8)
- Hiding in Plain Sight / VIPatch (visual-infrared fused face detection)
- Evaluating the Robustness of Segmentation Models against Adversarial Patches in Off-Road Environments (YOLOv11/12-seg)
- Backdoor Mitigation in Object Detection via Adversarial Fine-Tuning (YOLOv5)
- PhysAIGuard (KAUST): a multi-layer physical-AI defense with a patch sentinel

### Paywalled: try the CSUSM library

- Focus Matters: Advancing Adversarial Patch Transferability through Contextual Perception and Gradient-Prior Masking (IEEE)
- Adversarial Contrastive Learning for Black-box Ensembled Adversarial Attacks on Object Detection (IEEE)
- Breaking Rigidity in Adversarial Patch Attacks (Springer)
- Segment and inpaint: Defending object detectors with a unified segment and inpaint paradigm (Pattern Recognition)
- An adversarial patch defense system based on patch detection and occlusion-aware image restoration (Cluster Computing)
- Spatially robust and visually stealthy physical adversarial attacks on object detection systems (Applied Soft Computing)
- MPQD-ADM: High-efficiency adversarial patch defense based on mixed pixel quality differences (Knowledge-Based Systems)
- Physical Adversarial Patch Attacks on Drone-Based Object Detection: the Digital-to-Physical Domain Gap (link was dead)
