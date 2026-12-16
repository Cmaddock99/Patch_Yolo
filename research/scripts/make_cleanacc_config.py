# Builds research/config/research_queries_cleanacc.yaml + seed_papers_cleanacc.yaml from the defense config.
# Theme (2026-12-14, after bn_check_v1 = BN_PART): hardening a detector without losing clean accuracy.
import copy, yaml, pathlib

cfg_dir = pathlib.Path.home() / "Adversarial_Patch/research/config"
base = yaml.safe_load((cfg_dir / "research_queries_defense.yaml").read_text())
cfg = copy.deepcopy(base)

cfg["queries"] = [
    # keeping clean accuracy while hardening
    "adversarial training object detection clean accuracy trade-off",
    "adversarial fine-tuning object detector preserve clean performance",
    "knowledge distillation adversarial training object detection",
    "self-distillation adversarial robustness object detector",
    "feature distillation clean teacher adversarial training",
    "robustness accuracy trade-off adversarial training detector",
    "adversarial patch training object detector clean mAP drop",
    "patch adversarial training YOLO clean accuracy",
    # BatchNorm and normalization during adversarial training
    "auxiliary batch normalization adversarial examples",
    "batch normalization adversarial training clean accuracy",
    "mixture batch normalization adversarial robustness",
    "AdvProp object detection",
    # weight space and parameter-efficient fixes
    "weight interpolation robust fine-tuning accuracy",
    "model soups weight averaging adversarial robustness",
    "parameter-efficient adversarial fine-tuning",
    "LoRA adversarial robustness fine-tuning vision",
    "adapter modules adversarial robustness object detection",
    "catastrophic forgetting fine-tuning object detector",
    "fine-tuning distorts pretrained features robustness",
    # patch hardening for detectors specifically
    "adversarial training against universal adversarial patches",
    "meta adversarial training universal patch",
    "physically realizable attacks adversarial training detector",
    "shortcut learning adversarial training object detection",
    "adversarial clothing defense adversarial training person detector",
    # evaluating a hardened detector
    "adaptive attack adversarially trained object detector",
    "evaluating adversarial training object detection patch attacks",
    "robust overfitting adversarial training early stopping",
    "free adversarial training efficient object detection",
]

b = cfg["ranking"]["keyword_boosts"]
# Cap the old themes so they don't dominate (research-loop.md pitfall: boosts decide what floats up).
for k in list(b):
    b[k] = min(b[k], 3.0)
# Architecture words floated plain detector papers last time: cut them hard.
for k in ["hungarian", "hungarian matching", "bipartite matching", "one-to-one assignment", "one2one",
          "one-to-many", "one2many", "DETR", "detection transformer", "RT-DETR", "transformer detector",
          "object query", "sinkhorn", "differentiable matching", "auxiliary head", "dual head", "YOLOv9",
          "YOLOv10", "end-to-end object detection", "DAB-DETR", "DINO", "deformable DETR", "assignment",
          "matching loss", "set prediction", "loss design", "certified", "certifiably", "provably",
          "provable", "purification", "inpainting", "frequency", "anomaly"]:
    if k in b:
        b[k] = min(b[k], 1.0)
b.update({
    "adversarial training": 4.0,
    "adversarial fine-tuning": 4.0,
    "clean accuracy": 4.0,
    "clean performance": 3.5,
    "accuracy trade-off": 4.0,
    "trade-off": 2.5,
    "distillation": 4.0,
    "self-distillation": 4.0,
    "knowledge distillation": 4.0,
    "teacher": 2.5,
    "batch normalization": 4.0,
    "batchnorm": 4.0,
    "auxiliary batch": 4.0,
    "advprop": 4.0,
    "weight averaging": 3.5,
    "weight interpolation": 3.5,
    "model soup": 3.5,
    "parameter-efficient": 3.5,
    "lora": 3.0,
    "adapter": 3.0,
    "catastrophic forgetting": 3.5,
    "universal patch": 4.0,
    "adversarial patch": 4.0,
    "object detection": 3.0,
    "yolo": 3.0,
    "detector": 2.0,
    "robust overfitting": 3.0,
    "shortcut": 3.0,
})
cfg["ranking"]["required_terms"] = ["adversarial", "attack", "perturbation", "robust", "robustness"]
# Classification-only AT papers are fine here (most of the clean-accuracy literature is classification).
sp = cfg["ranking"]["soft_penalties"]
sp["image classification"] = 0.0
sp["cifar"] = -1.0
cfg["output"]["ranked_top_n"] = 40

header = ("# Clean-accuracy hardening loop config (added 2026-12-14, after bn_check_v1 = BN_PART).\n"
          "# Built from research_queries_defense.yaml by make_cleanacc_config.py; old theme boosts capped at 3.0.\n"
          "# Run with: research/run_loop.sh cleanacc research/config/research_queries_cleanacc.yaml "
          "research/config/seed_papers_cleanacc.yaml\n")
(cfg_dir / "research_queries_cleanacc.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))

seeds = {
    "huang2026_inscat": ("Huang et al. (2026) InsCAT", "Detectors Learn the Wrong Thing: Shortcut-Resistant Adversarial Training Against Physically Realizable Attacks", "2607.21243", None),
    "li2025_pbcat": ("Li et al. (2025) PBCAT", "PBCAT: Patch-based composite adversarial training against physically realizable attacks on object detection", "2506.23581", None),
    "metzen2021_mat": ("Metzen et al. (2021) MAT", "Meta Adversarial Training against Universal Patches", "2101.11453", None),
    "levi2025_kdat": ("Levi et al. (2025) KDAT", "KDAT: Inherent Adversarial Robustness via Knowledge Distillation with Adversarial Tuning for Object Detection Models", None, "10.1609/aaai.v39i5.32485"),
    "xie2020_advprop": ("Xie et al. (2020) AdvProp", "Adversarial Examples Improve Image Recognition", "1911.09665", None),
    "chen2021_det_advprop": ("Chen et al. (2021) Det-AdvProp", "Robust and Accurate Object Detection via Adversarial Learning", "2103.13886", None),
    "zhang2019_robust_det": ("Zhang & Wang (2019) Robust Object Detection", "Towards Adversarially Robust Object Detection", "1907.10310", None),
    "zhang2019_trades": ("Zhang et al. (2019) TRADES", "Theoretically Principled Trade-off between Robustness and Accuracy", "1901.08573", None),
    "wortsman2022_wiseft": ("Wortsman et al. (2022) WiSE-FT", "Robust fine-tuning of zero-shot models", "2109.01903", None),
    "kumar2022_lpft": ("Kumar et al. (2022) LP-FT", "Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution", "2202.10054", None),
}
out = {"seeds": {}}
for key, (label, title, ax, doi) in seeds.items():
    s = {"label": label, "title": title}
    if doi:
        s["doi"] = doi
    if ax:
        s["arxiv_id"] = ax
    out["seeds"][key] = s
(cfg_dir / "seed_papers_cleanacc.yaml").write_text(
    "# Seeds for the clean-accuracy hardening loop (added 2026-12-14).\n"
    "# Every arXiv ID was checked against the arXiv API on 2026-12-14; KDAT has no arXiv version (DOI checked on Crossref).\n"
    + yaml.safe_dump(out, sort_keys=False, allow_unicode=True))
print(len(cfg["queries"]), "queries;", len(out["seeds"]), "seeds")
