# Citation Expansion Reading List

Generated candidates: 322

## 1. Segment and Complete: Defending Object Detectors against Adversarial Patch Attacks with Robust Patch Detection
- Score: 45.987
- Verification state: candidate
- Year: 2022
- Venue: IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings - IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Alexander Levine, Chun Pong Lau, Jiang Liu, Rama Chellappa, Soheil Feizi
- DOI: 10.1109/cvpr52688.2022.01455
- arXiv: N/A
- Citations: 180
- Sources: openalex
- Queries matched: seed:ji2021_adyolo, seed:naseer2019_lgs, seed:xiang2021_detectorguard, seed:xiang2021_patchguard, seed:zhang2019_robust_object_detection
- Keywords hit: adaptive attack, adversarial patch, adversarial training, defend, defending, defense, detector, localization, object detection, patch detection, physical, removal, robustness
- Landing page: https://doi.org/10.1109/cvpr52688.2022.01455
- PDF: https://arxiv.org/pdf/2112.04532
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo, origin_seed:naseer2019_lgs, origin_seed:xiang2021_detectorguard, origin_seed:xiang2021_patchguard, origin_seed:zhang2019_robust_object_detection

**Abstract snippet:** Object detection plays a key role in many security-critical systems. Adversarial patch attacks, which are easy to implement in the physical world, pose a serious threat to state-of-the-art object detectors. Developing reliable defenses for object detectors against patch attacks is critical but severely understudied. In this paper, we propose Segment and Complete defense (SAC), a general framework for defending object detectors against patch attacks through detection and removal of adversarial patches. We first train a patch segmenter that outputs patch masks which provide pixel-level localization of adversarial patches. We then propose a self adversarial training algorithm to robustify the patch segmenter. In addition, we design a robust shape completion algorithm, which is guaranteed to r

## 2. Robust Object Detection Under Adversarial Patch Attacks in Vision-Based Navigation
- Score: 40.098
- Verification state: candidate
- Year: 2025
- Venue: Automation
- Publisher: Multidisciplinary Digital Publishing Institute
- Authors: Hamidreza Jafarnejadsani, Haotian Gu, Hyung Jin Yoon
- DOI: 10.3390/automation6030044
- arXiv: N/A
- Citations: 4
- Sources: openalex
- Queries matched: seed:tarchoun2023_jedi, seed:xiang2023_objectseeker, seed:xu2023_patchzero
- Keywords hit: adaptive attack, adversarial patch, adversarial training, defend, defense, detector, object detection, patch detection, provable, robustness, yolo
- Landing page: https://doi.org/10.3390/automation6030044
- PDF: N/A
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:tarchoun2023_jedi, origin_seed:xiang2023_objectseeker, origin_seed:xu2023_patchzero

**Abstract snippet:** In vision-guided autonomous robots, object detectors play a crucial role in perceiving the environment for path planning and decision-making. However, adaptive adversarial patch attacks undermine the resilience of detector-based systems. Strengthening object detectors against such adaptive attacks enhances the robustness of navigation systems. Existing defenses against patch attacks are primarily designed for stationary scenes and struggle against adaptive patch attacks that vary in scale, position, and orientation in dynamic environments. In this paper, we introduce Ad_YOLO+, an efficient and effective plugin that extends Ad_YOLO to defend against white-box patch-based image attacks. Built on YOLOv5x with an additional patch detection layer, Ad_YOLO+ is trained on a specially crafted adve

## 3. Improving Adversarial Robustness Against Universal Patch Attacks Through Feature Norm Suppressing
- Score: 39.514
- Verification state: candidate
- Year: 2023
- Venue: IEEE Transactions on Neural Networks and Learning Systems
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Cheng Ming Yu, Jiansheng Chen, Yu Wang, Youze Xue, Huimin Ma
- DOI: 10.1109/tnnls.2023.3326871
- arXiv: N/A
- Citations: 14
- Sources: openalex
- Queries matched: seed:ji2021_adyolo
- Keywords hit: adaptive attack, adversarial patch, adversarial training, certified, defend, defending, defense, detector, patch detection, real-world, robustness
- Landing page: https://doi.org/10.1109/tnnls.2023.3326871
- PDF: N/A
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo

**Abstract snippet:** Universal adversarial patch attacks, which are readily implemented, have been validated to be able to fool real-world deep convolutional neural networks (CNNs), posing a serious threat to practical computer vision systems based on CNNs. Unfortunately, current defending approaches are severely understudied facing the following problems. Patch detection-based methods suffer from dramatic performance drops against white-box or adaptive attacks since they rely heavily on empirical clues. Methods based on adversarial training or certified defense are difficult to be scaled up to large-scale datasets or complex practical networks due to prohibitively high computational overhead or over strong assumptions on the network structure. In this article, we focus on two cases of widely adopted universal

## 4. PatchZero: Defending against Adversarial Patch Attacks by Detecting and Zeroing the Patch
- Score: 36.667
- Verification state: candidate
- Year: 2023
- Venue: IEEE Winter Conference on Applications of Computer Vision
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Kaijie Cai, Ke Xu, Ram Nevatia, Yao Xiao, Zhaoheng Zheng
- DOI: 10.1109/wacv56688.2023.00461
- arXiv: N/A
- Citations: 87
- Sources: openalex
- Queries matched: seed:liu2022_sac, seed:naseer2019_lgs, seed:xiang2021_detectorguard
- Keywords hit: adaptive attack, adversarial patch, adversarial training, defend, defending, defense, detector, object detection, physical, real-world, transfer
- Landing page: https://doi.org/10.1109/wacv56688.2023.00461
- PDF: https://arxiv.org/pdf/2207.01795
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:liu2022_sac, origin_seed:naseer2019_lgs, origin_seed:xiang2021_detectorguard

**Abstract snippet:** Adversarial patch attacks mislead neural networks by injecting adversarial pixels within a local region. Patch attacks can be highly effective in a variety of tasks and physically realizable via attachment (e.g. a sticker) to the real-world objects. Despite the diversity in attack patterns, adversarial patches tend to be highly textured and different in appearance from natural images. We exploit this property and present PatchZero, a general defense pipeline against white-box adversarial patches without retraining the downstream classifier or detector. Specifically, our defense detects adversaries at the pixel-level and "zeros out" the patch region by repainting with mean pixel values. We further design a two-stage adversarial training scheme to defend against the stronger adaptive attacks

## 5. PatchGuard: A Provably Robust Defense against Adversarial Patches via Small Receptive Fields and Masking
- Score: 32.068
- Verification state: candidate
- Year: 2020
- Venue: arXiv (Cornell University)
- Publisher: Cornell University
- Authors: Arjun Nitin Bhagoji, Chong Xiang, Prateek Mittal, Vikash Sehwag
- DOI: 10.48550/arxiv.2005.10884
- arXiv: N/A
- Citations: 150
- Sources: openalex
- Queries matched: seed:tarchoun2023_jedi, seed:xiang2022_patchcleanser
- Keywords hit: adversarial patch, defend, defending, defense, masking, physical, provable, provably, robustness
- Landing page: http://arxiv.org/abs/2005.10884
- PDF: https://arxiv.org/pdf/2005.10884
- Updated/retracted flag: no
- Notes: origin_direction:referenced, origin_seed:tarchoun2023_jedi, origin_seed:xiang2022_patchcleanser

**Abstract snippet:** Localized adversarial patches aim to induce misclassification in machine learning models by arbitrarily modifying pixels within a restricted region of an image. Such attacks can be realized in the physical world by attaching the adversarial patch to the object to be misclassified, and defending against such attacks is an unsolved/open problem. In this paper, we propose a general defense framework called PatchGuard that can achieve high provable robustness while maintaining high clean accuracy against localized adversarial patches. The cornerstone of PatchGuard involves the use of CNNs with small receptive fields to impose a bound on the number of features corrupted by an adversarial patch. Given a bounded number of corrupted features, the problem of designing an adversarial patch defense r

## 6. PBCAT: Patch-Based Composite Adversarial Training Against Physically Realizable Attacks on Object Detection
- Score: 32.05
- Verification state: candidate
- Year: 2025
- Venue: IEEE/CVF International Conference on Computer Vision (ICCV)
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Jie Shi, Wei Zhang, Xiao Li, Xiaolin Hu, Yifan Huang
- DOI: 10.1109/iccv51701.2025.02267
- arXiv: N/A
- Citations: 9
- Sources: openalex
- Queries matched: seed:ji2021_adyolo, seed:tarchoun2023_jedi, seed:xu2023_patchzero
- Keywords hit: adversarial patch, adversarial training, defend, defending, defense, detector, object detection, physical, robustness
- Landing page: https://doi.org/10.1109/iccv51701.2025.02267
- PDF: https://arxiv.org/pdf/2506.23581
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo, origin_seed:tarchoun2023_jedi, origin_seed:xu2023_patchzero

**Abstract snippet:** Object detection plays a crucial role in many security-sensitive applications. However, several recent studies have shown that object detectors can be easily fooled by physically realizable attacks, \eg, adversarial patches and recent adversarial textures, which pose realistic and urgent threats. Adversarial Training (AT) has been recognized as the most effective defense against adversarial attacks. While AT has been extensively studied in the $l_\infty$ attack settings on classification models, AT against physically realizable attacks on object detectors has received limited exploration. Early attempts are only performed to defend against adversarial patches, leaving AT against a wider range of physically realizable attacks under-explored. In this work, we consider defending against vario

## 7. ObjectSeeker: Certifiably Robust Object Detection against Patch Hiding Attacks via Patch-agnostic Masking
- Score: 31.395
- Verification state: candidate
- Year: 2023
- Venue: IEEE Symposium on Security and Privacy (S&P)
- Publisher: IEEE Computer Society
- Authors: Alexander Valtchanov, Chong Xiang, Prateek Mittal, Saeed Mahloujifar
- DOI: 10.1109/sp46215.2023.10179319
- arXiv: N/A
- Citations: 57
- Sources: openalex
- Queries matched: seed:ji2021_adyolo, seed:naseer2019_lgs, seed:xiang2021_detectorguard, seed:zhang2019_robust_object_detection
- Keywords hit: adaptive attack, adversarial patch, certifiably, defend, detector, masking, object detection, physical, robustness
- Landing page: https://doi.org/10.1109/sp46215.2023.10179319
- PDF: https://arxiv.org/pdf/2202.01811
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo, origin_seed:naseer2019_lgs, origin_seed:xiang2021_detectorguard, origin_seed:zhang2019_robust_object_detection

**Abstract snippet:** Object detectors, which are widely deployed in security-critical systems such as autonomous vehicles, have been found vulnerable to patch hiding attacks. An attacker can use a single physically-realizable adversarial patch to make the object detector miss the detection of victim objects and undermine the functionality of object detection applications. In this paper, we propose ObjectSeeker for certifiably robust object detection against patch hiding attacks. The key insight in ObjectSeeker is patch-agnostic masking: we aim to mask out the entire adversarial patch without knowing the shape, size, and location of the patch. This masking operation neutralizes the adversarial effect and allows any vanilla object detector to safely detect objects on the masked images. Remarkably, we can evaluat

## 8. X-Detect: explainable adversarial patch detection for object detectors in retail
- Score: 31.119
- Verification state: candidate
- Year: 2024
- Venue: Machine Learning
- Publisher: Springer Science+Business Media
- Authors: Amit Giloni, Asaf Shabtai, Ikuya Morikawa, Omer Hofman, Toshiya Shimizu
- DOI: 10.1007/s10994-024-06548-5
- arXiv: N/A
- Citations: 13
- Sources: openalex
- Queries matched: seed:ji2021_adyolo, seed:xu2023_patchzero
- Keywords hit: adaptive attack, adversarial patch, defend, detecting adversarial, detector, object detection, patch detection, physical, real-world
- Landing page: https://doi.org/10.1007/s10994-024-06548-5
- PDF: https://link.springer.com/content/pdf/10.1007/s10994-024-06548-5.pdf
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo, origin_seed:xu2023_patchzero

**Abstract snippet:** Abstract Object detection models, which are widely used in various domains (such as retail), have been shown to be vulnerable to adversarial attacks. Existing methods for detecting adversarial attacks on object detectors have had difficulty detecting new real-life attacks. We present X-Detect, a novel adversarial patch detector that can: (1) detect adversarial samples in real time, allowing the defender to take preventive action; (2) provide explanations for the alerts raised to support the defender’s decision-making process, and (3) handle unfamiliar threats in the form of new attacks. Given a new scene, X-Detect uses an ensemble of explainable-by-design detectors that utilize object extraction, scene manipulation, and feature transformation techniques to determine whether an alert needs

## 9. Adversarial Patch Detection and Mitigation by Detecting High Entropy Regions
- Score: 31.096
- Verification state: candidate
- Year: 2023
- Venue: International Conference on Dependable Systems and Networks workshops
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Niklas Bunzel, Ashim Siwakoti, Gerrit Klause
- DOI: 10.1109/dsn-w58399.2023.00040
- arXiv: N/A
- Citations: 16
- Sources: openalex
- Queries matched: seed:ji2021_adyolo
- Keywords hit: adversarial patch, defend, defending, detector, mitigation, object detection, patch detection, physical, real-world, robustness
- Landing page: https://doi.org/10.1109/dsn-w58399.2023.00040
- PDF: N/A
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo

**Abstract snippet:** Neural networks have achieved remarkable performance in many applications, such as image classification and object detection, but security and robustness concerns have also been raised. Even the most advanced object detectors are vulnerable to localised patch attacks, where an adversary introduces a small adversarial patch into an image to either cause the detectors to miss real objects or to cause the detectors to detect objects that do not exist. Adversarial patches are able to force state-of-the-art object detectors to make false predictions with a high degree of confidence. These attacks can be carried out in the physical world, and defending against them is an open problem. In this paper, we propose a novel detection approach for real-world adversarial patches based on edge detection.

## 10. From Vulnerability to Robustness: A Survey of Patch Attacks and Defenses in Computer Vision
- Score: 30.612
- Verification state: candidate
- Year: 2025
- Venue: Electronics
- Publisher: Multidisciplinary Digital Publishing Institute
- Authors: Ronghua Xu, Xinyun Liu
- DOI: 10.3390/electronics14234553
- arXiv: N/A
- Citations: 10
- Sources: openalex
- Queries matched: seed:tarchoun2023_jedi, seed:xiang2023_objectseeker, seed:xu2023_patchzero
- Keywords hit: adaptive attack, adversarial patch, certified, defense, localization, physical, real-world, removal, robustness
- Landing page: https://doi.org/10.3390/electronics14234553
- PDF: https://www.mdpi.com/2079-9292/14/23/4553/pdf?version=1763715654
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:tarchoun2023_jedi, origin_seed:xiang2023_objectseeker, origin_seed:xu2023_patchzero

**Abstract snippet:** Adversarial patch attacks have emerged as a powerful and practical threat to machine learning models in vision-based tasks. Unlike traditional perturbation-based adversarial attacks, which often require imperceptible changes to the entire input, patch attacks introduce localized and visible modifications that can consistently mislead deep neural networks across varying conditions. Their physical realizability makes them particularly concerning for real-world security-critical applications. In response, a growing body of research has proposed diverse defense strategies, including input preprocessing, robust model training, detection-based approaches, and certified defense mechanisms. In this paper, we provide a comprehensive review of patch-based adversarial attacks and corresponding defens

## 11. CertMask: Certifiable Defense Against Adversarial Patches via Theoretically Optimal Mask Coverage
- Score: 29.916
- Verification state: candidate
- Year: 2026
- Venue: Proceedings of the AAAI Conference on Artificial Intelligence
- Publisher: Association for the Advancement of Artificial Intelligence
- Authors: Xuntao Lyu, Ching‐Chi Lin, Abdullah Al Arafat, Georg von der Brüggen, Jian-Jia Chen
- DOI: 10.1609/aaai.v40i10.37716
- arXiv: N/A
- Citations: 2
- Sources: openalex
- Queries matched: seed:xiang2022_patchcleanser
- Keywords hit: adversarial patch, certifiably, certified, defense, masking, physical, provably, real-world, robustness
- Landing page: https://doi.org/10.1609/aaai.v40i10.37716
- PDF: https://ojs.aaai.org/index.php/AAAI/article/download/37716/41678
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:xiang2022_patchcleanser

**Abstract snippet:** Adversarial patch attacks inject localized perturbations into images to mislead deep vision models. These attacks can be physically deployed, posing serious risks to real-world applications. In this paper, we propose CertMask, a certifiably robust defense that constructs a provably sufficient set of binary masks to neutralize patch effects with strong theoretical guarantees. While the state-of-the-art approach (PatchCleanser) requires two rounds of masking and incurs O(n^2) inference cost, CertMask performs only a single round of masking with O(n) time complexity, where n is the cardinality of the mask set to cover an input image. Our proposed mask set is computed using a mathematically rigorous coverage strategy that ensures each possible patch location is covered at least k times, provid

## 12. CertMask: Certifiable Defense Against Adversarial Patches via Theoretically Optimal Mask Coverage
- Score: 28.55
- Verification state: candidate
- Year: 2025
- Venue: AAAI Publications (The Association for the Advancement of Artificial Intelligence (AAAI))
- Publisher: Association for the Advancement of Artificial Intelligence
- Authors: Lyu, Xuntao, Ching‐Chi Lin, Abdullah Al Arafat, Georg von der Brüggen, Jian-Jia Chen
- DOI: 10.48550/arxiv.2511.09834
- arXiv: N/A
- Citations: 0
- Sources: openalex
- Queries matched: seed:xiang2022_patchcleanser
- Keywords hit: adversarial patch, certifiably, certified, defense, masking, physical, provably, real-world, robustness
- Landing page: https://ojs.aaai.org/index.php/AAAI/article/view/37716
- PDF: N/A
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:xiang2022_patchcleanser

**Abstract snippet:** Adversarial patch attacks inject localized perturbations into images to mislead deep vision models. These attacks can be physically deployed, posing serious risks to real-world applications. In this paper, we propose CertMask, a certifiably robust defense that constructs a provably sufficient set of binary masks to neutralize patch effects with strong theoretical guarantees. While the state-of-the-art approach (PatchCleanser) requires two rounds of masking and incurs $O(n^2)$ inference cost, CertMask performs only a single round of masking with $O(n)$ time complexity, where $n$ is the cardinality of the mask set to cover an input image. Our proposed mask set is computed using a mathematically rigorous coverage strategy that ensures each possible patch location is covered at least $k$ times

## 13. DetectorGuard: Provably Securing Object Detectors against Localized Patch Hiding Attacks
- Score: 28.403
- Verification state: candidate
- Year: 2021
- Venue: ACM SIGSAC Conference on Computer and Communications Security (CCS)
- Publisher: Association for Computing Machinery
- Authors: Chong Xiang, Prateek Mittal
- DOI: 10.1145/3460120.3484757
- arXiv: N/A
- Citations: 92
- Sources: openalex
- Queries matched: seed:naseer2019_lgs, seed:xiang2021_patchguard, seed:zhang2019_robust_object_detection
- Keywords hit: adversarial patch, certified, detector, object detection, physical, provable, provably, robustness
- Landing page: https://doi.org/10.1145/3460120.3484757
- PDF: https://dl.acm.org/doi/pdf/10.1145/3460120.3484757
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:naseer2019_lgs, origin_seed:xiang2021_patchguard, origin_seed:zhang2019_robust_object_detection

**Abstract snippet:** State-of-the-art object detectors are vulnerable to localized patch hiding attacks, where an adversary introduces a small adversarial patch to make detectors miss the detection of salient objects. The patch attacker can carry out a physical-world attack by printing and attaching an adversarial patch to the victim object; thus, it imposes a challenge for the safe deployment of object detectors. In this paper, we propose DetectorGuard as the first general framework for building provably robust object detectors against localized patch hiding attacks. DetectorGuard is inspired by recent advancements in robust image classification research; we ask: can we adapt robust image classifiers for robust object detection? Unfortunately, due to their task difference, an object detector naively adapted f

## 14. We Can Always Catch You: Detecting Adversarial Patched Objects WITH or WITHOUT Signature
- Score: 28.002
- Verification state: candidate
- Year: 2025
- Venue: IEEE Transactions on Dependable and Secure Computing
- Publisher: IEEE Computer Society
- Authors: Bin Liang, Jiachun Li, Jianan Feng, Jianjun Huang
- DOI: 10.1109/tdsc.2025.3596709
- arXiv: N/A
- Citations: 19
- Sources: openalex
- Queries matched: seed:ji2021_adyolo, seed:xiang2023_objectseeker, seed:xu2023_patchzero
- Keywords hit: adversarial patch, defense, detecting adversarial, detector, object detection, physical, surveillance, yolo
- Landing page: https://doi.org/10.1109/tdsc.2025.3596709
- PDF: https://arxiv.org/pdf/2106.05261
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo, origin_seed:xiang2023_objectseeker, origin_seed:xu2023_patchzero

**Abstract snippet:** Recently, object detection has proven vulnerable to adversarial patch attacks. The attackers holding a specially crafted patch can hide themselves from state-of-the-art detectors, e.g., YOLO, even in the physical world. This attack can bring serious security threats, such as escaping from surveillance cameras. How to effectively detect this kind of adversarial examples to catch potential attacks has become an important problem. In this paper, we propose two detection methods: the signature-based method and the signature-independent method. First, we identify two signatures of existing adversarial patches that can be utilized to precisely locate patches within adversarial examples. By employing the signatures, a fast signature-based method is developed to detect the adversarial objects. Sec

## 15. Revisiting Adversarial Patch Defenses on Object Detectors: Unified Evaluation, Large-Scale Dataset, and New Insights
- Score: 27.981
- Verification state: candidate
- Year: 2025
- Venue: IEEE/CVF International Conference on Computer Vision (ICCV)
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Chao Shen, Chen Ma, Chenhao Lin, Chong Zhang, Cong Wang
- DOI: 10.1109/iccv51701.2025.02179
- arXiv: N/A
- Citations: 8
- Sources: openalex
- Queries matched: seed:ji2021_adyolo, seed:tarchoun2023_jedi, seed:xiang2023_objectseeker
- Keywords hit: adaptive attack, adversarial patch, defend, defending, defense, detector, patch detection
- Landing page: https://doi.org/10.1109/iccv51701.2025.02179
- PDF: https://arxiv.org/pdf/2508.00649
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo, origin_seed:tarchoun2023_jedi, origin_seed:xiang2023_objectseeker

**Abstract snippet:** Developing reliable defenses against patch attacks on object detectors has attracted increasing interest. However, we identify that existing defense evaluations lack a unified and comprehensive framework, resulting in inconsistent and incomplete assessments of current methods. To address this issue, we revisit 11 representative defenses and present the first patch defense benchmark, involving 2 attack goals, 13 patch attacks, 11 object detectors, and 4 diverse metrics. This leads to the large-scale adversarial patch dataset with 94 types of patches and 94,000 images. Our comprehensive analyses reveal new insights: (1) The difficulty in defending against naturalistic patches lies in the data distribution, rather than the commonly believed high frequencies. Our new dataset with diverse patch

## 16. Defending Physical Adversarial Attack on Object Detection via Adversarial Patch-Feature Energy
- Score: 27.897
- Verification state: candidate
- Year: 2022
- Venue: ACM International Conference on Multimedia (ACM MM)
- Publisher: Association for Computing Machinery
- Authors: Taeheon Kim, Yong Man Ro, Youngjoon Yu
- DOI: 10.1145/3503161.3548362
- arXiv: N/A
- Citations: 33
- Sources: openalex
- Queries matched: seed:liu2022_sac, seed:xiang2021_detectorguard
- Keywords hit: adversarial patch, defend, defending, defense, masking, object detection, physical, robustness
- Landing page: https://doi.org/10.1145/3503161.3548362
- PDF: N/A
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:liu2022_sac, origin_seed:xiang2021_detectorguard

**Abstract snippet:** Object detection plays an important role in security-critical systems such as autonomous vehicles but has shown to be vulnerable to adversarial patch attacks. Existing defense methods are restricted to localized noise patches by removing noisy regions in the input image. However, adversarial patches have developed into natural-looking patterns which evade existing defenses. To address this issue, we propose a defense method based on a novel concept "Adversarial Patch- Feature Energy" (APE) which exploits common deep feature characteristics of an adversarial patch. Our proposed defense consists of APE-masking and APE-refinement which can be employed to defend against any adversarial patch on literature. Extensive experiments demonstrate that APE-based defense achieves impressive robustness

## 17. Fight Fire with Fire: Combating Adversarial Patch Attacks using Pattern-randomized Defensive Patches
- Score: 27.481
- Verification state: candidate
- Year: 2025
- Venue: IEEE Symposium on Security and Privacy (S&P)
- Publisher: IEEE Computer Society
- Authors: Jianan Feng, Jiachun Li, Changqing Miao, Jianjun Huang, Wei You
- DOI: 10.1109/sp61157.2025.00006
- arXiv: N/A
- Citations: 8
- Sources: openalex
- Queries matched: seed:xiang2023_objectseeker
- Keywords hit: adaptive attack, adversarial patch, defend, defending, defense, object detection, robustness
- Landing page: https://doi.org/10.1109/sp61157.2025.00006
- PDF: https://arxiv.org/pdf/2311.06122
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:xiang2023_objectseeker

**Abstract snippet:** Object detection has found extensive applications in various tasks, but it is also susceptible to adversarial patch attacks. The ideal defense should be effective, efficient, easy to deploy, and capable of withstanding adaptive attacks. In this paper, we adopt a counterattack strategy to propose a novel and general methodology for defending adversarial attacks. Two types of defensive patches, canary and woodpecker, are specially-crafted and injected into the model input to proactively probe or counteract potential adversarial patches. In this manner, adversarial patch attacks can be effectively detected by simply analyzing the model output, without the need to alter the target model. Moreover, we employ randomized canary and woodpecker injection patterns to defend against defense-aware att

## 18. HARP: Let Object Detector Undergo Hyperplasia to Counter Adversarial Patches
- Score: 26.518
- Verification state: candidate
- Year: 2023
- Venue: ACM International Conference on Multimedia (ACM MM)
- Publisher: Association for Computing Machinery
- Authors: Junzhe Cai, Shuiyan Chen, Heng Li, Beihao Xia, Zimin Mao
- DOI: 10.1145/3581783.3612421
- arXiv: N/A
- Citations: 6
- Sources: openalex
- Queries matched: seed:xiang2023_objectseeker
- Keywords hit: adaptive attack, adversarial patch, adversarial training, defend, defense, detector, robustness
- Landing page: https://doi.org/10.1145/3581783.3612421
- PDF: https://dl.acm.org/doi/pdf/10.1145/3581783.3612421
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:xiang2023_objectseeker

**Abstract snippet:** Adversarial patches can mislead object detectors to produce erroneous predictions. To defend against adversarial patches, one can take two types of protections on the model side, including modifying the detector itself (e.g., adversarial training) or attaching a new model in front of the detector. However, the former often deteriorates clean performance of detectors, and the latter may have high deployment costs caused by too many training parameters. Inspired by the phenomenon of "bone hyperplasia" in human bodies, we present a novel model-side adversarial patch defense, called HARP (Hyperplasia based Adversarial Patch defense). Just as bone hyperplasia can enhance bone strength and skeletal stability, the hyperostosia of detectors can also help to resist adversarial patches. Following th

## 19. Role of Spatial Context in Adversarial Robustness for Object Detection
- Score: 26.186
- Verification state: candidate
- Year: 2020
- Venue: IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Aniruddha Saha, Akshayvarun Subramanya, Koninika Patil, Hamed Pirsiavash
- DOI: 10.1109/cvprw50498.2020.00400
- arXiv: N/A
- Citations: 83
- Sources: openalex
- Queries matched: seed:ji2021_adyolo
- Keywords hit: adversarial patch, defend, defending, detector, object detection, robustness, yolo
- Landing page: https://doi.org/10.1109/cvprw50498.2020.00400
- PDF: https://mdsoar.org/bitstreams/ae177216-477e-4096-9c21-b0dfb278aefc/download
- Updated/retracted flag: no
- Notes: origin_direction:referenced, origin_seed:ji2021_adyolo

**Abstract snippet:** The benefits of utilizing spatial context in fast object detection algorithms have been studied extensively. Detectors increase inference speed by doing a single forward pass per image which means they implicitly use contextual reasoning for their predictions. However, one can show that an adversary can design adversarial patches which do not overlap with any objects of interest in the scene and exploit contextual reasoning to fool standard detectors. In this paper, we examine this problem and design category specific adversarial patches which make a widely used object detector like YOLO blind to an attacker chosen object category. We also show that limiting the use of spatial context during object detector training improves robustness to such adversaries. We believe the existence of conte

## 20. KDAT: Inherent Adversarial Robustness via Knowledge Distillation with Adversarial Tuning for Object Detection Models
- Score: 25.405
- Verification state: candidate
- Year: 2025
- Venue: Proceedings of the AAAI Conference on Artificial Intelligence
- Publisher: Association for the Advancement of Artificial Intelligence
- Authors: Amit Giloni, Asaf Shabtai, Edita Grolman, Idan Yankelev, Omer Hofman
- DOI: 10.1609/aaai.v39i5.32485
- arXiv: N/A
- Citations: 7
- Sources: openalex
- Queries matched: seed:xiang2023_objectseeker, seed:xu2023_patchzero
- Keywords hit: DETR, adversarial patch, defend, defense, object detection, physical, robustness
- Landing page: https://doi.org/10.1609/aaai.v39i5.32485
- PDF: https://ojs.aaai.org/index.php/AAAI/article/download/32485/34640
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:xiang2023_objectseeker, origin_seed:xu2023_patchzero

**Abstract snippet:** Adversarial patches pose a significant threat to computer vision models' integrity, decreasing the accuracy of various tasks, including object detection (OD). Most existing OD defenses exhibit a trade-off between enhancing the model's adversarial robustness and maintaining its performance on benign images. We propose KDAT (knowledge distillation with adversarial tuning), a novel mechanism that enhances the robustness of an OD model without compromising its performance on benign images or its inference time. Our method combines the knowledge distillation (KD) technique with the adversarial tuning concept to teach the model to match the predictions of adversarial images with those of their corresponding benign ones. To match these predictions, we designed four unique loss components, allowin

## 21. CrossCert: A Cross-Checking Detection Approach to Patch Robustness Certification for Deep Learning Models
- Score: 24.755
- Verification state: candidate
- Year: 2024
- Venue: Proceedings of the ACM on software engineering.
- Publisher: Association for Computing Machinery
- Authors: Qilin Zhou, Zhengyuan Wei, Haipeng Wang, Bo Jiang, W. K. Chan
- DOI: 10.1145/3660827
- arXiv: N/A
- Citations: 7
- Sources: openalex
- Queries matched: seed:xiang2022_patchcleanser
- Keywords hit: adversarial patch, certified, defend, defense, provable, robustness
- Landing page: https://doi.org/10.1145/3660827
- PDF: https://arxiv.org/pdf/2405.07668
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:xiang2022_patchcleanser

**Abstract snippet:** Patch robustness certification is an emerging kind of defense technique against adversarial patch attacks with provable guarantees. There are two research lines: certified recovery and certified detection. They aim to correctly label malicious samples with provable guarantees and issue warnings for malicious samples predicted to non-benign labels with provable guarantees, respectively. However, existing certified detection defenders suffer from protecting labels subject to manipulation, and existing certified recovery defenders cannot systematically warn samples about their labels. A certified defense that simultaneously offers robust labels and systematic warning protection against patch attacks is desirable. This paper proposes a novel certified defense technique called CrossCert. CrossC

## 22. Defending Against Physical Adversarial Patch attacks On Infrared Human Detection
- Score: 24.331
- Verification state: candidate
- Year: 2024
- Venue: Proceedings - International Conference on Image Processing
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Łukasz Strąk, Futa Waseda, Huy H. Nguyen, Yinqiang Zheng, Isao Echizen
- DOI: 10.1109/icip51287.2024.10647435
- arXiv: N/A
- Citations: 8
- Sources: openalex
- Queries matched: seed:ji2021_adyolo
- Keywords hit: adversarial patch, defend, defending, defense, human detection, physical, real-world
- Landing page: https://doi.org/10.1109/icip51287.2024.10647435
- PDF: https://arxiv.org/pdf/2309.15519
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo

**Abstract snippet:** Infrared detection is an emerging technique for safety-critical tasks owing to its remarkable anti-interference capability. However, recent studies have revealed that it is vulnerable to physically-realizable adversarial patches, posing risks in its real-world applications. To address this problem, we are the first to investigate defense strategies against adversarial patch attacks on infrared detection, especially human detection. We propose a straightforward defense strategy, patch-based occlusion-aware detection (POD), which efficiently augments training samples with random patches and subsequently detects them. POD not only robustly detects people but also identifies adversarial patch locations. Surprisingly, while being extremely computationally efficient, POD easily generalizes to st

## 23. Robust Prompt Optimization for Defending Language Models Against Jailbreaking Attacks
- Score: 23.852
- Verification state: candidate
- Year: 2024
- Venue: neural information processing systems
- Publisher: Neural Information Processing Systems Foundation
- Authors: Andy Zhou, Bo Li, Haohan Wang
- DOI: 10.52202/079017-1270
- arXiv: N/A
- Citations: 199
- Sources: openalex
- Queries matched: seed:nie2022_diffpure
- Keywords hit: adaptive attack, defend, defending, defense, robustness, transfer
- Landing page: https://doi.org/10.52202/079017-1270
- PDF: https://arxiv.org/pdf/2401.17263
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:nie2022_diffpure

**Abstract snippet:** Despite advances in AI alignment, large language models (LLMs) remain vulnerable to adversarial attacks or jailbreaking, in which adversaries can modify prompts to induce unwanted behavior. While some defenses have been proposed, they have not been adapted to newly proposed attacks and more challenging threat models. To address this, we propose an optimization-based objective for defending LLMs against jailbreaking attacks and an algorithm, Robust Prompt Optimization (RPO) to create robust system-level defenses. Our approach directly incorporates the adversary into the defensive objective and optimizes a lightweight and transferable suffix, enabling RPO to adapt to worst-case adaptive attacks. Our theoretical and experimental results show improved robustness to both jailbreaks seen during

## 24. PAD: Patch-Agnostic Defense against Adversarial Patch Attacks
- Score: 23.831
- Verification state: candidate
- Year: 2024
- Venue: IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings - IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Cong Zou, Lihua Jing, Rui Wang, Wenqi Ren, Xin Dong
- DOI: 10.1109/cvpr52733.2024.02310
- arXiv: N/A
- Citations: 89
- Sources: openalex
- Queries matched: seed:ji2021_adyolo, seed:liu2022_sac, seed:naseer2019_lgs, seed:tarchoun2023_jedi, seed:xiang2021_detectorguard, seed:xiang2021_patchguard, seed:xiang2023_objectseeker, seed:xu2023_patchzero, seed:zhang2019_robust_object_detection
- Keywords hit: adversarial patch, defense, detector, localization, physical, real-world, removal
- Landing page: https://doi.org/10.1109/cvpr52733.2024.02310
- PDF: https://arxiv.org/pdf/2404.16452
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo, origin_seed:liu2022_sac, origin_seed:naseer2019_lgs, origin_seed:tarchoun2023_jedi, origin_seed:xiang2021_detectorguard, origin_seed:xiang2021_patchguard, origin_seed:xiang2023_objectseeker, origin_seed:xu2023_patchzero, origin_seed:zhang2019_robust_object_detection

**Abstract snippet:** Adversarial patch attacks present a significant threat to real-world object detectors due to their practical feasibil-ity. Existing defense methods, which rely on attack data or prior knowledge, struggle to effectively address a wide range of adversarial patches. In this paper, we show two inherent characteristics of adversarial patches, semantic in-dependence and spatial heterogeneity, independent of their appearance, shape, size, quantity, and location. Seman-tic independence indicates that adversarial patches oper-ate autonomously within their semantic context, while spatial heterogeneity manifests as distinct image quality of the patch area that differs from original clean image due to the independent generation process. Based on these observations, we propose PAD, a novel adversarial

## 25. Real-World Adversarial Defense Against Patch Attacks Based on Diffusion Model
- Score: 23.502
- Verification state: candidate
- Year: 2025
- Venue: IEEE Transactions on Pattern Analysis and Machine Intelligence
- Publisher: IEEE Computer Society
- Authors: Caixin Kang, Hang Su, Shouwei Ruan, Xingxing Wei, Yinpeng Dong
- DOI: 10.1109/tpami.2025.3596462
- arXiv: N/A
- Citations: 19
- Sources: openalex
- Queries matched: seed:liu2022_sac, seed:tarchoun2023_jedi
- Keywords hit: adversarial patch, anomaly, defend, defense, localization, real-world, robustness
- Landing page: https://doi.org/10.1109/tpami.2025.3596462
- PDF: https://arxiv.org/pdf/2409.09406
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:liu2022_sac, origin_seed:tarchoun2023_jedi

**Abstract snippet:** Adversarial patches present significant challenges to the robustness of deep learning models, making the development of effective defenses become critical for real-world applications. This paper introduces DIFFender, a novel DIFfusion-based DeFender framework that leverages the power of a text-guided diffusion model to counter adversarial patch attacks. At the core of our approach is the discovery of the Adversarial Anomaly Perception (AAP) phenomenon, which enables the diffusion model to accurately detect and locate adversarial patches by analyzing distributional anomalies. DIFFender seamlessly integrates the tasks of patch localization and restoration within a unified diffusion model framework, enhancing defense efficacy through their close interaction. Additionally, DIFFender employs an

## 26. Dynamic Adversarial Patch for Evading Object Detection Models
- Score: 23.467
- Verification state: candidate
- Year: 2020
- Venue: arXiv (Cornell University)
- Publisher: Cornell University
- Authors: Shahar Hoory, Tzvika Shapira, Asaf Shabtai, Yuval Elovici
- DOI: 10.48550/arxiv.2010.13070
- arXiv: N/A
- Citations: 59
- Sources: openalex
- Queries matched: seed:tarchoun2023_jedi
- Keywords hit: adversarial patch, detector, evasion, object detection, real-world, transfer, transferability, yolo
- Landing page: http://arxiv.org/abs/2010.13070
- PDF: https://arxiv.org/pdf/2010.13070
- Updated/retracted flag: no
- Notes: origin_direction:referenced, origin_seed:tarchoun2023_jedi

**Abstract snippet:** Recent research shows that neural networks models used for computer vision (e.g., YOLO and Fast R-CNN) are vulnerable to adversarial evasion attacks. Most of the existing real-world adversarial attacks against object detectors use an adversarial patch which is attached to the target object (e.g., a carefully crafted sticker placed on a stop sign). This method may not be robust to changes in the camera's location relative to the target object; in addition, it may not work well when applied to nonplanar objects such as cars. In this study, we present an innovative attack method against object detectors applied in a real-world setup that addresses some of the limitations of existing attacks. Our method uses dynamic adversarial patches which are placed at multiple predetermined locations on a

## 27. PATCHOUT: Adversarial Patch Detection and Localization using Semantic Consistency
- Score: 23.098
- Verification state: candidate
- Year: 2025
- Venue: Neural Processing Letters
- Publisher: Springer Science+Business Media
- Authors: Dominic A. Simon, Rickard Ewetz, Sumit Jha
- DOI: 10.1007/s11063-025-11775-5
- arXiv: N/A
- Citations: 4
- Sources: openalex
- Queries matched: seed:tarchoun2023_jedi, seed:xiang2023_objectseeker
- Keywords hit: adaptive attack, adversarial patch, defense, localization, patch detection, real-world
- Landing page: https://doi.org/10.1007/s11063-025-11775-5
- PDF: https://link.springer.com/content/pdf/10.1007/s11063-025-11775-5.pdf
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:tarchoun2023_jedi, origin_seed:xiang2023_objectseeker

**Abstract snippet:** Abstract Computer vision systems are actively deployed in safety-critical applications such as autonomous vehicles. Real-world adversarial patches are capable of compromising the artificial intelligence (AI) systems with catastrophic outcomes. Existing defenses against patch attacks are based on identifying neurons, features, or gradients of high intensity. However, these defenses are vulnerable to weaker attacks that have less obvious attack signatures. In this paper, we propose the PATCHOUT framework that detects and locates adversarial patches using semantic consistency. Within patch detection, the key insight is that the top class predictions for an entity are semantically consistent for benign images, whereas they are inconsistent for attacked images. Within patch localization, it is

## 28. Scalable and Precise Patch Robustness Certification for Deep Learning Models with Top- $k$ Predictions
- Score: 23.05
- Verification state: candidate
- Year: 2025
- Venue: IEEE International Conference on Software Quality, Reliability and Security (QRS)
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Qilin Zhou, Haipeng Wang, Zhengyuan Wei, W. K. Chan
- DOI: 10.1109/qrs65678.2025.00030
- arXiv: N/A
- Citations: 0
- Sources: openalex
- Queries matched: seed:xiang2022_patchcleanser
- Keywords hit: adversarial patch, certified, defend, defending, provable, robustness
- Landing page: https://doi.org/10.1109/qrs65678.2025.00030
- PDF: https://arxiv.org/pdf/2507.23335
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:xiang2022_patchcleanser

**Abstract snippet:** Patch robustness certification is an emerging verification approach for defending against adversarial patch attacks with provable guarantees for deep learning systems. Certified recovery techniques guarantee the prediction of the sole true label of a certified sample. However, existing techniques, if applicable to top-$k$predictions, commonly conduct pairwise comparisons on those votes between labels, failing to certify the sole true label within the top$k$prediction labels precisely due to the inflation on the number of votes controlled by the attacker (i.e., attack budget); yet enumerating all combinations of vote allocation suffers from the combinatorial explosion problem. We propose CostCert, a novel, scalable, and precise voting-based certified recovery defender. CostCert verifies the

## 29. Defending Against Physically Realizable Attacks on Image Classification
- Score: 22.763
- Verification state: candidate
- Year: 2019
- Venue: arXiv (Cornell University)
- Publisher: Cornell University
- Authors: Tong Wu, Liang Tong, Yevgeniy Vorobeychik
- DOI: 10.48550/arxiv.1909.09552
- arXiv: N/A
- Citations: 118
- Sources: openalex
- Queries matched: seed:ji2021_adyolo
- Keywords hit: adversarial training, defend, defending, defense, physical, robustness
- Landing page: http://arxiv.org/abs/1909.09552
- PDF: https://arxiv.org/pdf/1909.09552
- Updated/retracted flag: no
- Notes: origin_direction:referenced, origin_seed:ji2021_adyolo

**Abstract snippet:** We study the problem of defending deep neural network approaches for image classification from physically realizable attacks. First, we demonstrate that the two most scalable and effective methods for learning robust models, adversarial training with PGD attacks and randomized smoothing, exhibit very limited effectiveness against three of the highest profile physical attacks. Next, we propose a new abstract adversarial model, rectangular occlusion attacks, in which an adversary places a small adversarially crafted rectangle in an image, and develop two approaches for efficiently computing the resulting adversarial examples. Finally, we demonstrate that adversarial training using our new attack yields image classification models that exhibit high robustness against the physically realizable

## 30. PatchGuard: Provable Defense against Adversarial Patches Using Masks on Small Receptive Fields.
- Score: 22.752
- Verification state: candidate
- Year: 2020
- Venue: arXiv (Cornell University)
- Publisher: Cornell University
- Authors: Chong Xiang, Arjun Nitin Bhagoji, Vikash Sehwag, Prateek Mittal
- DOI: N/A
- arXiv: N/A
- Citations: 19
- Sources: openalex
- Queries matched: seed:ji2021_adyolo
- Keywords hit: adaptive attack, adversarial patch, defense, masking, physical, provable, robustness
- Landing page: https://www.arxiv.org/pdf/2005.10884
- PDF: N/A
- Updated/retracted flag: no
- Notes: origin_direction:referenced, origin_seed:ji2021_adyolo

**Abstract snippet:** Localized adversarial patches aim to induce misclassification in machine learning models by arbitrarily modifying pixels within a restricted region of an image. Such attacks can be realized in the physical world by attaching the adversarial patch to the object to be misclassified. In this paper, we propose a general defense framework called PatchGuard that can achieve both high clean accuracy and provable robustness against localized adversarial patches. The cornerstone of PatchGuard is to use convolutional networks with small receptive fields that impose a bound on the number of features corrupted by an adversarial patch. Given a bound on the number of corrupted features, the problem of designing an adversarial patch defense reduces to that of designing a secure feature aggregation mechan

## 31. Certified Defenses for Adversarial Patches
- Score: 22.722
- Verification state: candidate
- Year: 2020
- Venue: arXiv (Cornell University)
- Publisher: Cornell University
- Authors: Ping-yeh Chiang, Renkun Ni, Ahmed Abdelkader, Chen Zhu, Christoph Studer
- DOI: 10.3929/ethz-b-000452593
- arXiv: N/A
- Citations: 190
- Sources: openalex
- Queries matched: seed:xiang2022_patchcleanser
- Keywords hit: adversarial patch, certified, defense, real-world, robustness, transfer
- Landing page: http://arxiv.org/abs/2003.06693
- PDF: https://arxiv.org/pdf/2003.06693
- Updated/retracted flag: no
- Notes: origin_direction:referenced, origin_seed:xiang2022_patchcleanser

**Abstract snippet:** Adversarial patch attacks are among one of the most practical threat models against real-world computer vision systems. This paper studies certified and empirical defenses against patch attacks. We begin with a set of experiments showing that most existing defenses, which work by pre-processing input images to mitigate adversarial patches, are easily broken by simple white-box adversaries. Motivated by this finding, we propose the first certified defense against patch attacks, and propose faster methods for its training. Furthermore, we experiment with different patch shapes for testing, obtaining surprisingly good robustness transfer across shapes, and present preliminary results on certified defense against sparse attacks. Our complete implementation can be found on: https://github.com/P

## 32. Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples
- Score: 22.5
- Verification state: candidate
- Year: 2018
- Venue: arXiv (Cornell University)
- Publisher: Cornell University
- Authors: Anish Athalye, David Wagner, Nicholas Carlini
- DOI: 10.48550/arxiv.1802.00420
- arXiv: N/A
- Citations: 3543
- Sources: openalex
- Queries matched: seed:liu2022_sac, seed:naseer2019_lgs, seed:nie2022_diffpure, seed:xu2023_patchzero
- Keywords hit: certified, defense, gradient masking, masking, obfuscated gradients
- Landing page: http://arxiv.org/abs/1802.00420
- PDF: https://arxiv.org/pdf/1802.00420
- Updated/retracted flag: no
- Notes: origin_direction:referenced, origin_seed:liu2022_sac, origin_seed:naseer2019_lgs, origin_seed:nie2022_diffpure, origin_seed:xu2023_patchzero

**Abstract snippet:** We identify obfuscated gradients, a kind of gradient masking, as a phenomenon that leads to a false sense of security in defenses against adversarial examples. While defenses that cause obfuscated gradients appear to defeat iterative optimization-based attacks, we find defenses relying on this effect can be circumvented. We describe characteristic behaviors of defenses exhibiting the effect, and for each of the three types of obfuscated gradients we discover, we develop attack techniques to overcome it. In a case study, examining non-certified white-box-secure defenses at ICLR 2018, we find obfuscated gradients are a common occurrence, with 7 of 9 defenses relying on obfuscated gradients. Our new attacks successfully circumvent 6 completely, and 1 partially, in the original threat model ea

## 33. Ensemble Adversarial Training: Attacks and Defenses
- Score: 22.5
- Verification state: candidate
- Year: 2017
- Venue: arXiv (Cornell University)
- Publisher: Cornell University
- Authors: Alexey Kurakin, Dan Boneh, Florian Tramèr, Ian Goodfellow, Nicolas Papernot
- DOI: 10.48550/arxiv.1705.07204
- arXiv: N/A
- Citations: 3139
- Sources: openalex
- Queries matched: seed:athalye2018_obfuscated_gradients, seed:naseer2019_lgs, seed:tramer2020_adaptive_attacks
- Keywords hit: adversarial training, defend, defense, robustness, transfer, transferability
- Landing page: http://arxiv.org/abs/1705.07204
- PDF: https://arxiv.org/pdf/1705.07204
- Updated/retracted flag: no
- Notes: origin_direction:referenced, origin_seed:athalye2018_obfuscated_gradients, origin_seed:naseer2019_lgs, origin_seed:tramer2020_adaptive_attacks

**Abstract snippet:** Adversarial examples are perturbed inputs designed to fool machine learning models. Adversarial training injects such examples into training data to increase robustness. To scale this technique to large datasets, perturbations are crafted using fast single-step methods that maximize a linear approximation of the model's loss. We show that this form of adversarial training converges to a degenerate global minimum, wherein small curvature artifacts near the data points obfuscate a linear approximation of the loss. The model thus learns to generate weak perturbations, rather than defend against strong ones. As a result, we find that adversarial training remains vulnerable to black-box attacks, where we transfer perturbations computed on undefended models, as well as to a powerful novel single

## 34. Defending from Physically-Realizable Adversarial Attacks through Internal Over-Activation Analysis
- Score: 22.347
- Verification state: candidate
- Year: 2023
- Venue: Proceedings of the AAAI Conference on Artificial Intelligence
- Publisher: Association for the Advancement of Artificial Intelligence
- Authors: Alessandro Biondi, Fabio Brau, Federico Nesti, Giorgio Buttazzo, Giulio Rossolini
- DOI: 10.1609/aaai.v37i12.26758
- arXiv: N/A
- Citations: 24
- Sources: openalex
- Queries matched: seed:liu2022_sac, seed:xiang2021_detectorguard
- Keywords hit: defend, defending, defense, object detection, physical, real world, robustness
- Landing page: https://doi.org/10.1609/aaai.v37i12.26758
- PDF: https://ojs.aaai.org/index.php/AAAI/article/download/26758/26530
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:liu2022_sac, origin_seed:xiang2021_detectorguard

**Abstract snippet:** This work presents Z-Mask, an effective and deterministic strategy to improve the adversarial robustness of convolutional networks against physically-realizable adversarial attacks. The presented defense relies on specific Z-score analysis performed on the internal network features to detect and mask the pixels corresponding to adversarial objects in the input image. To this end, spatially contiguous activations are examined in shallow and deep layers to suggest potential adversarial regions. Such proposals are then aggregated through a multi-thresholding mechanism. The effectiveness of Z-Mask is evaluated with an extensive set of experiments carried out on models for semantic segmentation and object detection. The evaluation is performed with both digital patches added to the input images

## 35. Structured Adversarial Self-Supervised Learning for Robust Object Detection in Remote Sensing Images
- Score: 22.271
- Verification state: candidate
- Year: 2024
- Venue: IEEE Transactions on Geoscience and Remote Sensing
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Cong Zhang, Kin‐Man Lam, Tianshan Liu, Yui‐Lam Chan, Qi Wang
- DOI: 10.1109/tgrs.2024.3375398
- arXiv: N/A
- Citations: 81
- Sources: openalex
- Queries matched: seed:zhang2019_robust_object_detection
- Keywords hit: adversarial fine-tuning, adversarial training, fine-tuning, masking, object detection, robustness, transfer, transferability
- Landing page: https://doi.org/10.1109/tgrs.2024.3375398
- PDF: N/A
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:zhang2019_robust_object_detection

**Abstract snippet:** Object detection plays a crucial role in scene understanding and has extensive practical applications. In the field of remote sensing object detection, both detection accuracy and robustness are of significant concern. Existing methods heavily rely on sophisticated adversarial training strategies that tend to improve robustness at the expense of accuracy. However, detection robustness is not always indicative of improved accuracy. Therefore, in this paper, we research how to enhance robustness, while still preserving high accuracy, or even improve both simultaneously, with simple vanilla adversarial training or even in the absence thereof. In pursuit of a solution, we first conduct an exploratory investigation by shifting our attention from adversarial training, referred to as adversarial

## 36. Jedi: Entropy-Based Localization and Removal of Adversarial Patches
- Score: 21.674
- Verification state: candidate
- Year: 2023
- Venue: IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings - IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings
- Publisher: Institute of Electrical and Electronics Engineers
- Authors: Anouar Ben Khalifa, Bilel Tarchoun, Ihsen Alouani, Mohamed Ali Mahjoub, Nael Abu‐Ghazaleh
- DOI: 10.1109/cvpr52729.2023.00398
- arXiv: N/A
- Citations: 88
- Sources: openalex
- Queries matched: seed:naseer2019_lgs, seed:xiang2021_patchguard
- Keywords hit: adversarial patch, defense, localization, physical, real-world, removal
- Landing page: https://doi.org/10.1109/cvpr52729.2023.00398
- PDF: https://arxiv.org/pdf/2304.10029
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:naseer2019_lgs, origin_seed:xiang2021_patchguard

**Abstract snippet:** Real-world adversarial physical patches were shown to be successful in compromising state-of-the-art models in a variety of computer vision applications. Existing defenses that are based on either input gradient or features analysis have been compromised by recent GAN-based attacks that generate naturalistic patches. In this paper, we propose Jedi, a new defense against adversarial patches that is resilient to realistic patch attacks. Jedi tackles the patch localization problem from an information theory perspective; leverages two new ideas: (1) it improves the identification of potential patch regions using entropy analysis: we show that the entropy of adversarial patches is high, even in naturalistic patches; and (2) it improves the localization of adversarial patches, using an autoencod

## 37. Segment and Recover: Defending Object Detectors Against Adversarial Patch Attacks
- Score: 21.266
- Verification state: candidate
- Year: 2025
- Venue: Journal of Imaging
- Publisher: Multidisciplinary Digital Publishing Institute
- Authors: Haotian Gu, Hamidreza Jafarnejadsani
- DOI: 10.3390/jimaging11090316
- arXiv: N/A
- Citations: 2
- Sources: openalex
- Queries matched: seed:xiang2023_objectseeker
- Keywords hit: adversarial patch, defend, defending, defense, detector, object detection, surveillance
- Landing page: https://doi.org/10.3390/jimaging11090316
- PDF: N/A
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:xiang2023_objectseeker

**Abstract snippet:** Object detection is used to automatically identify and locate specific objects within images or videos for applications like autonomous driving, security surveillance, and medical imaging. Protecting object detection models against adversarial attacks, particularly malicious patches, is crucial to ensure reliable and safe performance in safety-critical applications, where misdetections can lead to severe consequences. Existing defenses against patch attacks are primarily designed for stationary scenes and struggle against adversarial image patches that vary in scale, position, and orientation in dynamic environments.In this paper, we introduce SAR, a patch-agnostic defense scheme based on image preprocessing that does not require additional model training. By integration of the patch-agnos

## 38. PatchCURE: Improving Certifiable Robustness, Model Utility, and Computation Efficiency of Adversarial Patch Defenses
- Score: 21.25
- Verification state: candidate
- Year: 2023
- Venue: arXiv (Cornell University)
- Publisher: Cornell University
- Authors: Chong Xiang, Tong Wu, Sihui Dai, Jonathan Petit, Suman Jana
- DOI: 10.48550/arxiv.2310.13076
- arXiv: N/A
- Citations: 9
- Sources: openalex
- Queries matched: seed:xiang2022_patchcleanser
- Keywords hit: adversarial patch, certified, defend, defense, robustness
- Landing page: http://arxiv.org/abs/2310.13076
- PDF: https://arxiv.org/pdf/2310.13076
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:xiang2022_patchcleanser

**Abstract snippet:** State-of-the-art defenses against adversarial patch attacks can now achieve strong certifiable robustness with a marginal drop in model utility. However, this impressive performance typically comes at the cost of 10-100x more inference-time computation compared to undefended models -- the research community has witnessed an intense three-way trade-off between certifiable robustness, model utility, and computation efficiency. In this paper, we propose a defense framework named PatchCURE to approach this trade-off problem. PatchCURE provides sufficient "knobs" for tuning defense performance and allows us to build a family of defenses: the most robust PatchCURE instance can match the performance of any existing state-of-the-art defense (without efficiency considerations); the most efficient P

## 39. I Don't Know You, But I Can Catch You: Real-Time Defense against Diverse Adversarial Patches for Object Detectors
- Score: 20.914
- Verification state: candidate
- Year: 2024
- Venue: ACM SIGSAC Conference on Computer and Communications Security (CCS)
- Publisher: Association for Computing Machinery
- Authors: Jinwen He, Kai Chen, Yue Zhao, Zijin Lin
- DOI: 10.1145/3658644.3670317
- arXiv: N/A
- Citations: 21
- Sources: openalex
- Queries matched: seed:ji2021_adyolo, seed:tarchoun2023_jedi, seed:xiang2021_detectorguard, seed:xiang2023_objectseeker, seed:xu2023_patchzero
- Keywords hit: adversarial patch, defense, detector, object detection, physical, robustness
- Landing page: https://doi.org/10.1145/3658644.3670317
- PDF: N/A
- Updated/retracted flag: no
- Notes: origin_direction:cited_by, origin_seed:ji2021_adyolo, origin_seed:tarchoun2023_jedi, origin_seed:xiang2021_detectorguard, origin_seed:xiang2023_objectseeker, origin_seed:xu2023_patchzero

**Abstract snippet:** Deep neural networks (DNNs) have revolutionized the field of computer vision like object detection with their unparalleled performance. However, existing research has shown that DNNs are vulnerable to adversarial attacks. In the physical world, an adversary could exploit adversarial patches to implement a Hiding Attack (HA) which patches the target object to make it disappear from the detector, and an Appearing Attack (AA) which fools the detector into misclassifying the patch as a specific object. Recently, many defense methods for detectors have been proposed to mitigate the potential threats of adversarial patches. However, such methods still have limitations in generalization, robustness and efficiency. Most defenses are only effective against the HA, leaving the detector vulnerable to

## 40. Adversarial Logit Pairing
- Score: 20.0
- Verification state: candidate
- Year: 2018
- Venue: arXiv (Cornell University)
- Publisher: Cornell University
- Authors: Elette Boyle, Kurakin, Alexey, Vinod Vaikuntanathan
- DOI: 10.48550/arxiv.1803.06373
- arXiv: N/A
- Citations: 710
- Sources: openalex
- Queries matched: seed:xu2023_patchzero
- Keywords hit: adversarial training, defend, defending, defense
- Landing page: http://arxiv.org/abs/1803.06373
- PDF: https://arxiv.org/pdf/1803.06373
- Updated/retracted flag: no
- Notes: origin_direction:referenced, origin_seed:xu2023_patchzero

**Abstract snippet:** In this paper, we develop improved techniques for defending against adversarial examples at scale. First, we implement the state of the art version of adversarial training at unprecedented scale on ImageNet and investigate whether it remains effective in this setting - an important open scientific question (Athalye et al., 2018). Next, we introduce enhanced defenses using a technique we call logit pairing, a method that encourages logits for pairs of examples to be similar. When applied to clean examples and their adversarial counterparts, logit pairing improves accuracy on adversarial examples over vanilla adversarial training; we also find that logit pairing on clean examples only is competitive with adversarial training in terms of accuracy on two datasets. Finally, we show that adversa
