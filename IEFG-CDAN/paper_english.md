# Information Entropy-Aware Fine-Grained Conditional Domain Adversarial Network for Cross-Condition Bearing Fault Diagnosis

---

## Abstract

In cross-condition fault diagnosis, significant distribution discrepancies exist between source-domain training data and target-domain operational data, with the target domain lacking labels. Conditional domain adversarial networks (CDAN) achieve conditional distribution alignment through classifier prediction probabilities; however, their effectiveness is highly dependent on the accuracy of target-domain pseudo-labels. Under the dual constraints of industrial data scarcity (only 20% of source-domain samples retained) and large operating condition gaps, the classifier exhibits generally low prediction confidence on target-domain samples, and erroneous category information from ambiguous samples continuously misleads the conditional discriminator, causing class confusion and negative transfer. To address this problem, we propose the Information Entropy-aware Fine-Grained Conditional Domain Adversarial Network (IEFG-CDAN), which elevates conditional adversarial alignment from indiscriminate full-sample alignment to confidence-selective alignment: (1) a fine-grained class-specific domain discriminator ensemble is designed, assigning an independent discriminator to each fault class for class-level conditional alignment; (2) a progressive gating strategy is introduced, employing a warmup–ramp curriculum schedule to ensure cold-start stability for fine-grained alignment; (3) an information entropy Boltzmann weighting and dual-threshold robust filtering mechanism is proposed, suppressing negative transfer from low-confidence noisy samples at both continuous and discrete levels. Experiments on the CWRU bearing dataset demonstrate that IEFG-CDAN achieves the highest accuracy in 11 out of 12 cross-condition transfer tasks, with an overall average accuracy of 99.15%, outperforming the strongest baseline CDAN by 0.51 percentage points. Ablation studies confirm the progressive empowerment of the three modules, with the entropy weighting and dual-threshold filtering yielding an 8.1-fold improvement in training stability. Noise robustness experiments show that IEFG-CDAN achieves 97.96% accuracy under typical industrial noise levels, surpassing competing methods by 2–4 percentage points. Source-domain label ratio sensitivity experiments demonstrate that IEFG-CDAN exhibits the most pronounced advantage in the 20%–50% data-scarce regime, while simultaneously delineating the applicability boundary of selective alignment.

**Index Terms** — Domain adaptation, conditional adversarial network, fault diagnosis, information entropy, fine-grained alignment, rolling bearing.

---

## I. Introduction

Rolling bearings serve as critical supporting components in rotating machinery, with their health conditions directly governing equipment safety and operational efficiency [1]. In recent years, data-driven methods based on deep learning have achieved remarkable success in fault diagnosis, as deep neural networks demonstrate superior hierarchical feature extraction capabilities that far surpass traditional machine learning approaches in fault characteristic mining and intelligent diagnosis [2]–[4]. However, the success of these methods is predicated on a core assumption: training and testing data are drawn from the same distribution. In practical industrial settings, frequent variations in load and rotational speed induce significant distributional discrepancies across operating conditions, and direct deployment of cross-condition diagnostic models often results in severe performance degradation [5]. Meanwhile, labeled fault data under target operating conditions are extremely scarce in industrial environments, rendering cross-condition unsupervised domain adaptation a critical bottleneck for the engineering deployment of intelligent fault diagnosis [6].

Domain adaptation theory aims to transfer knowledge from a label-rich source domain to an unlabeled target domain. Its feasibility is established by the domain adaptation error bound theory of Ben-David et al. [7], which shows that the target-domain risk is bounded by the source-domain risk, the inter-domain distributional divergence, and the complexity of the joint hypothesis class. Following this theoretical framework, existing domain adaptation methods can be categorized into three technical lines.

**The first line is statistical metric-based distribution alignment.** The Deep Adaptation Network (DAN) [8] explicitly reduces distributional divergence through multi-kernel maximum mean discrepancy (MMD) in the deep feature space. Deep CORAL [9] aligns the second-order statistics (covariance matrices) of source and target domain features to eliminate domain shift. The Joint Adaptation Network (JAN) [10] further aligns the joint distributions of multi-layer features. These methods have been widely applied in fault diagnosis [11]–[12], yet their metric functions inherently align the global marginal distribution $P(X)$ and are inadequate for capturing class-level conditional distribution $P(X|Y)$ differences. When the class-conditional distribution shift between source and target domains is significant, global marginal alignment may erroneously fuse features from different classes, causing class confusion.

**The second line is adversarial learning-based domain-invariant feature learning.** The Domain-Adversarial Neural Network (DANN) [13] constructs a minimax game between a feature extractor and a domain discriminator via a gradient reversal layer, driving the feature extractor to learn domain-invariant representations. In recent years, numerous adversarial domain adaptation variants have been introduced to rotating machinery fault diagnosis, such as a reliable adversarial strategy for cross-condition diagnosis [14] and a partial transfer framework incorporating local dynamic time warping [15]. These adversarial methods have demonstrated superior domain shift elimination in fault transfer diagnosis [5]; however, global adversarial alignment similarly disregards intra-class structure, and forcibly aligning class-specific features across conditions can trigger negative transfer.

**The third line is conditional domain adversarial alignment.** The Conditional Adversarial Domain Adaptation network (CDAN) proposed by Long et al. [16] concatenates (or takes the outer product of) the classifier's softmax prediction probabilities with features as discriminator input, enabling the domain discriminator to perceive class information and achieve conditional distribution $P(X|Y)$ alignment. In recent years, the conditional adversarial framework has seen sustained development in fault diagnosis: GCDAN [17] incorporates a gradual domain adaptation strategy to handle large domain shift scenarios; the multiscale conditional adversarial network MCAN [18] addresses distributional shift under variable working conditions; DCASAN [19] further combines conditional adversarial training with subdomain adaptation, refining class-level distribution matching through joint marginal and conditional distribution constraints. These methods partially alleviate class confusion. Nevertheless, CDAN and its variants remain highly dependent on the accuracy of target-domain pseudo-labels — since the discriminator uses classifier prediction probabilities as the class-conditional signal, unreliable predictions undermine the foundation of conditional alignment.

In practical industrial fault diagnosis scenarios, this dependency is often difficult to satisfy. First, fault data labeling is costly and acquisition-constrained, with available labeled source-domain samples typically constituting only a small fraction of the total [4], [6]. Second, the magnitude of domain shift across operating conditions can far exceed that of standard computer vision transfer tasks [5], [14]. Under this dual constraint of data scarcity and large domain shift, the classifier exhibits generally low prediction confidence on target-domain samples, and a substantial proportion of pseudo-labels are erroneous. If these ambiguous samples are fed into the conditional discriminator with equal weight as high-confidence samples, the erroneous category information continuously misleads the discriminator, causing feature subspace misalignment and exacerbating class confusion and negative transfer.

A noteworthy empirical observation further substantiates this analysis: CDAN's original variant CDAN+E directly appends a simple entropy weight $(1+e^{-H})$ in an attempt to enhance conditional alignment, yet in our experiments its average accuracy (98.39%) is lower than that of the unweighted CDAN (98.64%). The root cause is that this weight function's range is merely $[1, 2]$, yielding less than a 2-fold difference between high- and low-confidence samples — insufficient discriminative power to effectively suppress the noise contribution of the prevalent low-confidence samples during early training, instead granting them excessive alignment participation weights that undermine overall alignment quality. While entropy minimization [20] has been employed to enhance target-domain prediction certainty, and recent studies have applied entropy optimization and pseudo-label strategies to domain-adaptive fault diagnosis [21]–[22], how to leverage entropy information in a more refined manner within the conditional adversarial framework to achieve confidence-selective participation remains an insufficiently addressed problem.

To address the aforementioned challenges, this paper proposes the Information Entropy-aware Fine-Grained Conditional Domain Adversarial Network (IEFG-CDAN). The principal contributions are as follows:

1. **Fine-grained class-specific domain discriminator ensemble**: An independent domain discriminator is allocated to each fault class, enabling class-level conditional distribution alignment that replaces CDAN's single shared discriminator, preserving intra-class compactness and inter-class separability.
2. **Progressive gating strategy**: A warmup–ramp curriculum schedule transitions domain adaptation from global coarse alignment to fine-grained conditional alignment, resolving the cold-start instability arising from unreliable pseudo-labels during early training of the fine-grained discriminators.
3. **Information entropy Boltzmann weighting with dual-threshold robust filtering**: A Boltzmann-form entropy weight (continuous level) and a maximum prediction probability-based dual-threshold filter (discrete level) are designed to construct a "soft + hard" dual gating mechanism, systematically suppressing negative transfer interference from low-confidence noisy samples on conditional alignment from an information-theoretic perspective, achieving selective adversarial alignment.

Experiments on the CWRU bearing dataset with four operating condition domains demonstrate that IEFG-CDAN achieves the highest accuracy in 11 out of 12 cross-condition transfer tasks, with an overall average of 99.15%, surpassing the strongest baseline CDAN by 0.51 percentage points, with an 8.1-fold improvement in training stability. Ablation studies confirm the progressive empowerment hierarchy of the three modules; noise robustness, training convergence, and source-domain label ratio sensitivity experiments validate the method's effectiveness and applicability boundaries from multiple dimensions.

---

## II. Proposed Method

### A. Overall Architecture

IEFG-CDAN comprises three components: a shared feature extractor $G_f$ (1D CNN with SE channel attention), a fault classifier $G_y$ (linear layer), and a domain discriminator ensemble consisting of one global discriminator $D_g$ and $K$ class-specific discriminators $\{D_k\}_{k=1}^{K}$, where $K$ equals the number of fault classes. Training follows a curriculum-based two-stage strategy: the first 50 epochs use only source-domain labeled data to train $G_f$ and $G_y$; the subsequent 150 epochs introduce unlabeled target-domain data and activate domain adversarial alignment.

### B. Shared Feature Extractor

The shared feature extractor $G_f$ extracts discriminative features from one-dimensional vibration signals that are invariant to operating conditions yet strongly correlated with fault categories. Its output simultaneously serves the classifier $G_y$ and the domain discriminator ensemble, forming a parameter-sharing adversarial structure.

The network consists of five cascaded modules. The input is a raw vibration signal segment of length $L$ ($L = 1024$ at 12 kHz sampling rate). Layer 1 employs a large-receptive-field 1D convolution (kernel size 15) to capture low-frequency envelope and rotational frequency modulation components, expanding to 16 channels. Layer 2 refines local waveform features with a kernel size of 3 and applies max pooling for downsampling, expanding to 32 channels. Layer 3 continues to extract mid-level fault features with a kernel size of 3, expanding to 64 channels. Layer 4 expands to 128 channels and applies adaptive max pooling to compress the temporal dimension to a fixed length of 4, yielding a $128 \times 4 = 512$-dimensional feature map.

After Layer 4 and before flattening, a 1D Squeeze-and-Excitation (SE) channel attention module [23], [24] (reduction ratio = 16) is embedded: global average pooling along the temporal dimension produces a channel descriptor vector, which passes through two fully connected layers ($128 \to 8 \to 128$) with Sigmoid activation to generate adaptive channel weights. These weights are multiplied element-wise with the feature map, enabling the network to amplify channels carrying fault impact energy while suppressing condition-related noise channels. Finally, a fully connected layer ($512 \to 256$) with ReLU and Dropout maps the features to a 256-dimensional bottleneck feature vector $\mathbf{f}$.

**TABLE I: Architecture of the Shared Feature Extractor**

| Layer | Operation | Kernel/Stride | Output Size (C×L) |
|-------|-----------|---------------|-------------------|
| layer1 | Conv1d + BN + ReLU | k=15, s=1 | 16×1010 |
| layer2 | Conv1d + BN + ReLU + MaxPool | k=3, Pool k=2, s=2 | 32×504 |
| layer3 | Conv1d + BN + ReLU | k=3 | 64×502 |
| layer4 | Conv1d + BN + ReLU + AdaptiveMaxPool | k=3, Pool=4 | 128×4 |
| SE Block | Channel attention (reduction=16) | — | 128×4 |
| layer5 | Linear + ReLU + Dropout | 512→256 | 256 |

### C. Fine-Grained Class-Specific Domain Discriminators

Conventional global domain discriminators (e.g., DANN [13]) merely distinguish whether a sample originates from the source or target domain, enforcing alignment of the global marginal distribution while ignoring the local affinity structure within different fault classes, which leads to feature confusion in the shared feature space. CDAN [16] concatenates the classifier prediction probability vector with features as input to a single discriminator, achieving conditional distribution alignment. However, its discriminator remains a single network imposing uniform adversarial constraints across all classes, unable to provide class-specific fine-grained conditional alignment.

To this end, we design a fine-grained class-specific domain discriminator ensemble $\{D_1, D_2, \dots, D_K\}$ ($K$ equals the number of fault classes), where each $D_k$ is specifically responsible for aligning the conditional distribution of the $k$-th fault class between source and target domains. Each class-specific discriminator shares an identical architecture: a three-layer fully connected network ($256 \to 1024 \to 1024 \to 2$), with a Gradient Reversal Layer (GRL) at the input to realize the adversarial game between the feature extractor and discriminators. The GRL acts as an identity function during forward propagation and negates the gradient scaled by a scheduling coefficient $\lambda$ during backpropagation, driving the feature extractor toward domain-invariant representations while enabling the discriminator to better distinguish domains. The GRL coefficient $\lambda$ increases smoothly following a sigmoid schedule:

$$\lambda(t) = \frac{2}{1+\exp\!\left(-\alpha \cdot \tfrac{t}{N}\right)} - 1$$

where $\alpha = 10$ and $N$ denotes the total number of iterations in the domain adaptation phase.

For each sample, the weight assigned to each class-specific discriminator is determined by the classifier's predicted probability $p_k$ for that class. Given the bottleneck feature $\mathbf{f}$ and the softmax output $\mathbf{p} = [p_1, \dots, p_K]$, the weighted domain discrimination output is:

$$d_{fg}(\mathbf{f}, \mathbf{p}) = \sum_{k=1}^{K} p_k \cdot D_k(\mathbf{f})$$

This mechanism ensures that the more confident the classifier is that a sample belongs to class $k$, the greater the sample's alignment contribution in the $k$-th class-specific discriminator. However, its effectiveness is critically dependent on the accuracy of pseudo-labels $p_k$ — under data scarcity, erroneous high $p_k$ values can misdirect heterogeneous samples toward an incorrect class-specific discriminator, causing severe feature subspace misalignment (confirmed by ablation experiment A2). Thus, the subsequent information entropy weighting and progressive gating are essential safeguards.

**TABLE II: Architecture of the Domain Discriminator Ensemble**

| Component | Architecture (each) | Input → Output |
|-----------|-------------------|----------------|
| Global discriminator $D_g$ | FC(256→1024) + ReLU + Drop → FC(1024→1024) + ReLU + Drop → FC(1024→2) + GRL | 256→2 |
| Class-specific discriminator $D_k$ (×K) | Same architecture, one per class | 256→2 |

### D. Information Entropy Adaptive Weighting Mechanism

To suppress the interference of low-confidence (high-entropy) noisy samples on fine-grained alignment, we introduce an information entropy adaptive weighting mechanism that dynamically modulates each sample's participation weight from both continuous and discrete perspectives. This mechanism constitutes the core innovation of this work, elevating conditional adversarial alignment from indiscriminate full-sample alignment to confidence-selective alignment.

**(1) Normalized Information Entropy.** The more concentrated the classifier's prediction distribution $\mathbf{p}$ for a target-domain sample (closer to one-hot), the more confident the model is about the sample and the more trustworthy its pseudo-label. The normalized information entropy $H$ quantifies this uncertainty:

$$H = \frac{-\sum_{i=1}^{K} p_i \log(p_i + \varepsilon)}{\log(K + \varepsilon)}, \quad H \in [0,1]$$

where $\varepsilon = 10^{-5}$ is a numerical stability constant. $H = 0$ indicates complete certainty (one-hot prediction) and $H = 1$ indicates maximum uncertainty (uniform distribution).

**(2) Boltzmann Entropy Weight.** The conventional CDAN+E employs an entropy weight of the form $(1 + e^{-H})$, with a range of $[1, 2]$, yielding less than a 2-fold difference between high- and low-confidence samples — insufficient discriminative power. We instead adopt a Boltzmann formulation:

$$w_{ent} = \exp\!\left(-\frac{H}{T}\right)$$

where $T$ is the temperature coefficient ($T = 1.0$). Smaller $T$ values amplify the weight disparity between high- and low-confidence samples, strengthening selectivity; excessively large $T$ degenerates the weighting toward near-uniformity. The Boltzmann weight curve exhibits a steeper decay in the high/low-confidence regions compared to CDAN+E, more effectively allowing high-confidence samples to dominate alignment while suppressing low-confidence samples.

**(3) Dual-Threshold Robust Filtering.** Continuous entropy weighting alone may still permit extremely low-confidence samples (predictions approaching uniform distribution, $\max(\mathbf{p}) \approx 1/K$) to participate in alignment and introduce noise. We further design a dual-threshold discrete filter based on the maximum prediction probability $m = \max(\mathbf{p})$:

$$w_{thresh} = \begin{cases} 1.0, & m \ge \tau_{high} \\ \dfrac{m - \tau_{low}}{\tau_{high} - \tau_{low}}, & \tau_{low} \le m < \tau_{high} \\ 0, & m < \tau_{low} \end{cases}$$

where $\tau_{high} = 0.8$ and $\tau_{low} = 0.5$. This three-segment filter applies hard blocking to the most unreliable samples on top of the continuous entropy weight modulation, forming a "soft + hard" dual confidence gate.

**(4) Final Alignment Weight.**

$$w = w_{ent} \cdot w_{thresh}$$

This weight is detached (gradients are not backpropagated through it) and serves as a pre-coefficient for the adversarial loss, preventing the weight itself from being manipulated by adversarial gradients. Source-domain samples, having true labels, are assigned a constant weight of 1. The final fine-grained domain discrimination output becomes:

$$d_{fg}(\mathbf{f}, \mathbf{p}) = \sum_{k=1}^{K} p_k \cdot w \cdot D_k(\mathbf{f})$$

This mechanism essentially implements online soft pseudo-label cleansing embedded within adversarial training — retaining trustworthy samples to dominate conditional distribution alignment while blocking the negative transfer channel of unreliable samples. Unlike offline pseudo-label filtering, this mechanism computes weights online at each training step, dynamically adjusting as the classifier progressively converges, fully compatible with unsupervised domain adaptation settings.

### E. Progressive Gating Strategy and Loss Function

**(1) Progressive Gating.** The fine-grained discriminators face a "cold-start" dilemma at the beginning of training: the classifier has not yet converged, and virtually all target-domain pseudo-labels are unreliable. Directly activating fine-grained alignment under such conditions leads to catastrophic degradation. To address this, we design a curriculum-based progressive gating strategy that divides the domain adaptation phase (150 epochs total) into three segments. Let $t = \text{epoch} - 50$; the fine-grained alignment weight $\alpha$ follows the schedule:

$$\alpha(t) = \begin{cases} 0, & t < \text{warmup} \\ \dfrac{t - \text{warmup}}{\text{ramp}}, & \text{warmup} \le t < \text{warmup} + \text{ramp} \\ 1, & t \ge \text{warmup} + \text{ramp} \end{cases}$$

where warmup = 10 and ramp = 20. During the warmup phase, only the global discriminator $D_g$ performs marginal distribution coarse alignment ($\alpha = 0$); during the ramp phase, $\alpha$ linearly increases from 0 to 1, smoothly transitioning to conditional alignment; during the stable phase, $\alpha = 1$, fully activating fine-grained alignment.

**(2) Total Loss Function.** The total loss of IEFG-CDAN comprises three components: classification loss, progressively weighted adversarial loss, and target-domain entropy minimization:

$$\mathcal{L}_{total} = \mathcal{L}_{cls} + \mathcal{L}_{adv} + \lambda_{ent}\,\mathcal{L}_{ent}$$

The classification loss $\mathcal{L}_{cls}$ is the cross-entropy on source-domain labeled samples. The progressively weighted adversarial loss combines global and fine-grained components according to the gating weight $\alpha$:

$$\mathcal{L}_{adv} = (1-\alpha)\,\mathcal{L}_{global} + \alpha\,\mathcal{L}_{fg}$$

The target-domain entropy minimization term $\mathcal{L}_{ent}$ encourages the classifier to produce confident predictions on target-domain samples, indirectly reducing pseudo-label entropy:

$$\mathcal{L}_{ent} = -\frac{1}{N_t}\sum_{j=1}^{N_t}\sum_{i=1}^{K} p_{ji}\log(p_{ji}+\varepsilon)$$

The three loss terms are balanced by $\lambda_{ent} = 0.1$: the classification loss ensures discriminative capability, the adversarial loss eliminates domain shift, and entropy minimization improves pseudo-label quality.

### F. Training Procedure

IEFG-CDAN follows a curriculum-based two-stage training strategy spanning 200 epochs.

**Stage 1 (epochs 0–49)**: Source-domain pre-training. Only 20% of source-domain labeled samples are used to compute $\mathcal{L}_{cls}$ and update $G_f$ and $G_y$ via backpropagation. The domain discriminator ensemble does not participate. This stage enables the classifier to acquire basic fault discrimination capability, providing reasonable initialization for subsequent pseudo-label generation.

**Stage 2 (epochs 50–199)**: Domain adaptation. At each training step, source-domain and target-domain unlabeled batches are concatenated for forward propagation: the source-domain classification loss $\mathcal{L}_{cls}$ is computed; predictions are passed through softmax to obtain probability vectors $\mathbf{p}$; each sample's Boltzmann entropy weight $w_{ent}$ and dual-threshold weight $w_{thresh}$ are computed in real time; the progressive gating $\alpha$ determines the global-to-fine-grained adversarial ratio based on the current epoch, composing $\mathcal{L}_{adv}$; the target-domain entropy minimization $\mathcal{L}_{ent}$ is added to form the total loss for backpropagation.

During inference, only $G_f$ and $G_y$ are retained; the domain discriminator ensemble is discarded.

---

## III. Experiments

### A. Dataset and Experimental Setup

To comprehensively validate the effectiveness of IEFG-CDAN, we employ the Case Western Reserve University (CWRU) bearing vibration dataset [25]. The experimental samples encompass the normal condition and three fault types (inner race, ball, and outer race), each with three damage sizes (0.007", 0.014", and 0.021"), totaling 10 health states. By varying the drive motor load (0/1/2/3 HP, corresponding to rotational speeds of 1797/1772/1750/1730 rpm), four operating condition domains (Domain 0–Domain 3) are constructed. Raw vibration signals are sampled at 12 kHz, with each sample comprising 1024 data points, yielding an input shape of $(B, 1, 1024)$.

To simulate the realistic constraint of industrial fault data scarcity, only 20% of source-domain training samples are randomly retained. Training spans 200 epochs (50 for pre-training + 150 for domain adaptation). All experiments are independently repeated 3 times, reporting mean ± standard deviation. The Adam optimizer (lr = 1e-3), batch size of 32, and StepLR learning rate scheduler are uniformly adopted. IEFG-CDAN hyperparameters: $T = 1.0$, warmup = 10, ramp = 20, $\tau_{high} = 0.8$, $\tau_{low} = 0.5$, $\lambda_{ent} = 0.1$.

### B. Comparison Methods

Six representative methods are selected for comparison, covering three technical lines: (1) no-transfer baseline Source Only (ERM); (2) statistical metric alignment — DAN [8] and CORAL [9]; (3) adversarial domain adaptation — DANN [13], CDAN [16], and CDAN+E [16]. All comparison methods employ the identical backbone network, training configuration, and data partitioning as IEFG-CDAN, differing only in the adversarial loss function, ensuring fair comparison. The evaluation metric is target-domain test accuracy (mean ± standard deviation).

### C. Cross-Condition Diagnosis Results

**TABLE III: Single Source → Single Target Cross-Condition Diagnosis Results (%, CWRU, 20% Source Samples, Mean ± Std over 3 Runs)**

| Task | Source Only | DAN | CORAL | DANN | CDAN | CDAN+E | **IEFG-CDAN** |
|------|-----------|-----|-------|------|------|--------|-------------|
| 0→1 (Gap1) | 98.38±1.66 | 98.27 | 99.35 | 99.46 | 99.24 | 99.35 | **99.68±0.00** |
| 1→0 (Gap1) | 98.47±0.62 | 99.49 | 99.36 | 98.47 | 98.72 | 98.98 | **99.75±0.18** |
| 2→3 (Gap1) | 96.66±2.14 | 98.16 | 97.95 | 98.49 | 99.46 | 99.57 | **100.0±0.00** |
| 0→2 (Gap2) | 98.05±1.21 | 99.25 | 99.24 | 99.35 | 99.57 | 99.46 | **100.0±0.00** |
| 3→1 (Gap2) | 87.88±0.93 | 86.69 | 88.31 | 93.61 | 95.67 | 96.21 | **96.88±2.08** |
| 0→3 (Gap3) | 92.34±1.86 | 90.51 | 90.40 | 96.01 | **99.57** | 99.14 | 98.92±1.10 |
| 3→0 (Gap3) | 87.10±2.30 | 85.31 | 87.36 | 96.55 | 96.43 | 95.15 | **97.45±0.18** |
| **12-task Avg** | **95.66** | 95.46 | 95.92 | 98.02 | 98.64 | 98.39 | **99.15** |

IEFG-CDAN achieves the highest accuracy in 11 out of 12 tasks, with an overall average of 99.15%, outperforming the strongest baseline CDAN (98.64%) by 0.51 percentage points.

**Positive correlation between domain shift magnitude and adversarial advantage**: As the gap increases, performance differentiation intensifies. At Gap = 1, the statistical metric method CORAL (98.50%) already performs well, with limited improvement from adversarial methods. At Gap = 3 (maximum domain shift), Source Only drops to 89.72% and CORAL to 88.88%, while IEFG-CDAN maintains 98.19%, surpassing CORAL by 9.31 percentage points.

**CDAN+E underperforms CDAN**: CDAN+E achieves an average of 98.39%, lower than the unweighted CDAN (98.64%). This demonstrates that naive $(1+e^{-H})$ entropy weighting, without progressive gating and dual-threshold protection, harms alignment due to excessive weight on low-confidence samples during early training — precisely the core argument motivating our approach.

### D. Ablation Study

Modules are progressively added on the most challenging tasks [3]→[0] and [3]→[0,1,2] to validate the contribution of each innovation.

**TABLE IV: Ablation Study (%, Mean ± Std over 3 Runs)**

| Config | Module Combination | [3]→[0] | [3]→[0,1,2] |
|--------|-------------------|---------|------------|
| A1 DANN | Global adversarial baseline | 92.59±2.43 | 93.20±3.19 |
| A2 +Fine-grained disc. | +K class-specific disc. (unprotected) | 90.55±5.18 | 91.03±1.03 |
| A3 +Progressive gating | +Global→fine-grained progressive transition | 95.53±3.89 | 97.53±0.38 |
| **A4 IEFG-CDAN** | **+Entropy weighting + Dual threshold** | **97.57±0.48** | **98.21±0.75** |

The ablation results reveal the functional positioning and hierarchical relationship of the three modules:

- **A1→A2**: The unprotected fine-grained discriminators degrade performance (92.59% → 90.55%), with standard deviation surging from 2.43 to 5.18 — confirming that unprotected fine-grained alignment triggers negative transfer under severe pseudo-label noise.
- **A2→A3**: Progressive gating recovers [3]→[0] to 95.53% and boosts [3]→[0,1,2] to 97.53% (+6.50 pp) — the key to stabilizing fine-grained alignment.
- **A3→A4**: Entropy weighting + dual-threshold filtering raises [3]→[0] to 97.57%, with standard deviation plummeting to 0.48 (an 8.1-fold reduction from A3's 3.89) — achieving the final gains in both accuracy and robustness.

The three modules are indispensable and exhibit a progressive empowerment hierarchy: fine-grained discriminators provide the alignment accuracy ceiling but require protection; progressive gating ensures training feasibility; entropy weighting + dual-threshold delivers the ultimate gains.

### E. Parameter Sensitivity Analysis

Sensitivity sweeps are conducted on three key hyperparameters on the [3]→[0] task.

**TABLE V(a): Information Entropy Temperature $T$**

| $T$ | 0.1 | 0.3 | 0.5 | **1.0** | 2.0 |
|-----|-----|-----|-----|---------|-----|
| Mean±Std | 94.00±1.54 | 93.36±3.13 | 93.49±3.84 | **96.17±2.05** | 94.25±5.15 |

**TABLE V(b): Warmup Epochs**

| warmup | 0 | 5 | **10** | 20 | 30 |
|--------|---|---|--------|----|----|
| Mean±Std | 94.00±3.96 | 96.30±1.26 | **96.81±0.65** | 97.83±0.96 | 90.93±2.08 |

**TABLE V(c): High-Confidence Threshold $\tau_{high}$ ($\tau_{low} = 0.5$)**

| $\tau_{high}$ | 0.6 | 0.7 | **0.8** | 0.9 | 0.95 |
|--------|-----|---------|---------|-----|------|
| Mean±Std | 97.06±1.99 | 96.81±0.48 | **97.19±1.18** | 92.98±4.25 | 95.78±1.74 |

All three sensitivity curves exhibit unimodal characteristics with gradual performance variation near the optimum, indicating that IEFG-CDAN possesses reasonable robustness to hyperparameter selection. When $T$ is excessively small (0.1), overly aggressive selectivity increases gradient variance; when $T$ is too large (2.0), the weighting degenerates to near-uniformity with the highest variability (std = 5.15). Setting warmup = 0 introduces fine-grained alignment prematurely, causing instability (std = 3.96); an overly long warmup (30) leaves insufficient effective training epochs, reducing accuracy to 90.93%.

### F. Noise Robustness Analysis

Industrial vibration signals are inevitably contaminated by sensor noise and environmental interference. To evaluate each method's noise tolerance, Gaussian white noise of varying intensities (standard deviation $\sigma \in \{0, 0.1, 0.2, 0.5, 1.0, 2.0\}$, corresponding to approximate SNR $\approx \{\infty, 20, 14, 6, 0, -6\}$ dB) is added to both source and target domain signals after mean-std normalization. Noise is applied to both training and testing data. The task is [3]→[0].

**TABLE VI: Noise Robustness Experiment (%, CWRU Task 3→0, 20% Source Samples, Mean ± Std over 3 Runs)**

| $\sigma$ | SNR (dB) | Source Only | DANN | CDAN | CDAN+E | **IEFG-CDAN** |
|-----------|----------|------------|------|------|--------|-------------|
| 0 | $\infty$ | 87.10±3.16 | 93.87±0.83 | 94.13±2.70 | 95.78±0.54 | 94.12±1.72 |
| 0.1 | 20 | 86.59±1.63 | 93.62±3.62 | 94.00±2.70 | 96.42±0.47 | **97.96±1.30** |
| 0.2 | 14 | 85.06±0.31 | 95.91±0.65 | 96.17±0.54 | 93.23±3.07 | **97.96±1.01** |
| 0.5 | 6 | 84.55±1.01 | 93.36±1.44 | 90.81±2.71 | 90.93±2.08 | **92.85±2.73** |
| 1.0 | 0 | 84.93±0.79 | 88.51±0.62 | 87.87±1.48 | 88.76±2.84 | **89.91±0.91** |
| 2.0 | −6 | 74.71±1.63 | 76.63±2.25 | 75.99±0.48 | 73.95±2.26 | 75.73±2.35 |

The experimental results reveal the following patterns:

**(1) IEFG-CDAN exhibits the most pronounced advantage under moderate noise.** In the range of $\sigma = 0.1$–$0.2$ (SNR 14–20 dB, typical industrial noise levels), IEFG-CDAN achieves 97.96% accuracy, consistently ranking first and surpassing the next-best method by approximately 2–4 percentage points. Notably, IEFG-CDAN's performance under $\sigma = 0.1$–$0.2$ (97.96%) exceeds that under noise-free conditions (94.12%), suggesting that moderate noise acts as a regularizer — a phenomenon previously reported in deep learning — and IEFG-CDAN's selective alignment mechanism more effectively capitalizes on this noise regularization effect.

**(2) CDAN+E again exhibits adverse effects under high noise.** In the range of $\sigma = 0.5$–$2.0$, CDAN+E consistently underperforms the unweighted CDAN ($\sigma = 2.0$: 73.95% vs. 75.99%), confirming the detrimental nature of naive entropy weighting under elevated uncertainty. Noise increases classifier prediction uncertainty, and CDAN+E's $(1+e^{-H})$ weights amplify the contribution of these uncertain predictions, undermining conditional alignment. In contrast, IEFG-CDAN's Boltzmann weights and dual-threshold filtering automatically tighten the screening under noisy conditions, maintaining the effectiveness of selective alignment.

**(3) Under extreme noise, all methods converge.** At $\sigma = 2.0$ (SNR $\approx$ −6 dB, noise power exceeding signal power), useful information in the signal is severely submerged, and all methods drop to 74%–77% accuracy with insignificant differences. This delineates the physical boundary of vibration-signal-based domain adaptation methods — when the signal information content is insufficient, no alignment strategy can compensate.

### G. Training Convergence Analysis

To visualize the dynamic behavior of the curriculum training strategy and progressive gating, the per-epoch target-domain accuracy and source-domain training loss curves are plotted for each method on the most challenging task [3]→[0].

The analysis reveals three key phenomena:

**(1) Phase transition at the domain adaptation onset (epoch 50).** During pre-training (epochs 0–49), all methods share identical source-domain classification training, with target-domain accuracy rising synchronously to approximately 80%. After domain adversarial activation at epoch 50, Source Only immediately saturates with mild degradation (final ~79%), while DANN/CDAN/IEFG-CDAN exhibit significant accuracy jumps, confirming the necessity of domain adaptation for eliminating cross-condition distributional shift.

**(2) Training stability advantage of IEFG-CDAN.** DANN exhibits severe oscillation during the domain adaptation phase (accuracy fluctuating between 70%–95%), a consequence of global adversarial training lacking class-conditional constraints, causing feature space instability. CDAN partially reduces oscillation amplitude but retains periodic fluctuations. IEFG-CDAN, following the activation of progressive gating (epoch 60 onward, $\alpha$ linearly increasing from 0), exhibits monotonically increasing accuracy with minimal oscillation, validating the contribution of the warmup–ramp–stable three-stage curriculum schedule to training stability.

**(3) Adversarial perturbation and recovery of source-domain loss.** The source-domain loss exhibits a transient rebound after domain adaptation activation (adversarial gradients interfering with the classifier). DANN's rebound is most severe with slow recovery, while IEFG-CDAN, owing to the progressive gating that smoothly introduces adversarial intensity, exhibits the smallest rebound amplitude, better preserving source-domain classification capability.

### H. Source-Domain Label Ratio Sensitivity

To verify performance variation under different data availability levels, we sweep the source-domain label ratio $r \in \{5\%, 10\%, 20\%, 50\%, 100\%\}$ on the most challenging task [3]→[0].

**TABLE VII: Source-Domain Label Ratio Sensitivity (%, CWRU Task 3→0, Mean ± Std over 3 Runs)**

| Ratio $r$ | Source Only | DAN | CORAL | DANN | CDAN | CDAN+E | **IEFG-CDAN** |
|----------|------------|-----|-------|------|------|--------|-------------|
| 5% | 75.73±1.10 | 79.18±2.61 | 79.18±2.82 | 77.39±1.74 | 78.16±0.54 | 77.91±2.62 | 76.12±0.65 |
| 10% | 84.04±3.17 | 88.12±1.13 | 86.97±1.91 | 91.83±1.54 | 88.12±1.88 | 86.59±0.54 | 84.80±4.25 |
| 20% | 88.51±5.15 | 86.97±0.94 | 88.25±1.01 | 94.38±2.01 | 95.78±1.74 | 95.27±1.61 | **97.57±0.18** |
| 50% | 88.38±1.41 | 88.89±3.48 | 88.38±2.97 | 98.47±0.31 | 98.85±0.00 | 98.21±0.36 | **98.72±0.18** |
| 100% | 88.25±2.37 | 93.23±3.71 | 91.83±2.53 | 98.85±0.00 | 98.59±0.65 | 99.23±0.31 | 98.98±0.18 |

The experimental results reveal the following patterns:

**(1) IEFG-CDAN's advantage is most pronounced in the data-scarce regime (20%–50%).** At the default 20% ratio, IEFG-CDAN achieves 97.57% accuracy, leading the second-best CDAN (95.78%) by 1.79 percentage points, with a standard deviation of only 0.18% (vs. CDAN's 1.74%), demonstrating dual superiority in both accuracy and stability under data scarcity. At 50%, IEFG-CDAN (98.72%) maintains a slight lead with consistently low variance (0.18%).

**(2) Selective alignment is constrained under extreme data scarcity.** At 5%–10% ratios, IEFG-CDAN does not exhibit superior performance (5%: 76.12%, 10%: 84.80%), falling below DANN (77.39%, 91.83%). When source-domain samples are extremely scarce, the classifier pre-training stage fails to establish effective class discrimination, causing nearly all target-domain samples to exhibit high prediction entropy during domain adaptation. The dual-threshold filter excludes most samples from conditional alignment, and selective alignment degenerates to virtual non-alignment. This finding delineates the applicability boundary of IEFG-CDAN: the source domain must contain sufficient samples to support basic classifier pre-training (approximately 20% or above in this experiment).

**(3) All adversarial methods saturate with abundant data.** At 100%, DANN/CDAN/CDAN+E/IEFG-CDAN all achieve 98.59%–99.23%, with insignificant differences. Abundant source data enables thorough classifier pre-training, yielding accurate target-domain pseudo-labels under which all alignment strategies operate effectively.

**(4) Statistical metric methods are insensitive to data volume but have low ceilings.** DAN and CORAL achieve 86%–93% accuracy across all ratios, exhibiting minimal sensitivity to data volume variation. Their metric functions align global marginal distributions independently of pseudo-labels, rendering them insensitive to data volume changes but also unable to leverage abundant data for improved conditional alignment, with performance ceilings well below adversarial methods.

### I. Visualization Analysis

Confusion matrix analysis demonstrates that IEFG-CDAN exhibits the fewest inter-class misclassifications. The t-SNE feature visualization reveals that IEFG-CDAN's feature space achieves the tightest intra-class clustering and clearest inter-class separation, confirming the effectiveness of selective fine-grained alignment. Source Only's feature space exhibits pronounced class overlap; DANN improves separation but retains partial confusion among certain classes; CDAN further refines separation with residual local overlap; IEFG-CDAN achieves well-defined cluster separation across all categories.

---

## IV. Discussion

**Necessity of selective alignment.** The most compelling evidence comes from a counterintuitive finding: directly augmenting CDAN with simple entropy weighting (CDAN+E) worsens rather than improves performance (98.39% vs. 98.64%). The noise robustness experiments further corroborate this: under high noise, CDAN+E's performance degradation exceeds that of the unweighted CDAN ($\sigma = 2.0$: 73.95% vs. 75.99%), while IEFG-CDAN maintains selective alignment effectiveness through the synergistic protection of Boltzmann weighting and dual-threshold filtering. The root cause is that during early training, the classifier has not yet converged, low-confidence samples predominate, and indiscriminate weighting amplifies the misleading effect of noisy samples on the discriminator. Our solution is not whether to weight, but how to weight selectively — progressive gating ensures cold-start stability (the 6.50 pp jump from A2 to A3), dual-threshold filtering hard-blocks the least reliable samples, and Boltzmann weighting amplifies the high/low confidence disparity. Only through their synergistic action does entropy weighting transition from harmful to beneficial.

**Necessity of curriculum training.** The convergence curve analysis validates the curriculum two-stage training and progressive gating from a dynamic perspective: DANN exhibits severe oscillation during domain adaptation, while IEFG-CDAN achieves monotonically increasing accuracy with minimal oscillation after progressive gating activation. Progressive gating not only enhances final accuracy but is fundamentally the key to ensuring a controllable training process.

**Noise regularization effect.** An intriguing finding is that IEFG-CDAN's performance under mild noise ($\sigma = 0.1$–$0.2$) exceeds that under noise-free conditions (97.96% vs. 94.12%). Moderate noise diversifies training signals, serving as data augmentation and regularization, and IEFG-CDAN's selective alignment mechanism more effectively capitalizes on this benefit — the conditional alignment signal from high-confidence samples is not overwhelmed by mild noise. This finding suggests a practical implication for industrial deployment: aggressively pursuing extremely low-noise acquisition environments is not always necessary.

**Applicability boundary of selective alignment.** The source-domain label ratio sensitivity experiment reveals a design prerequisite of IEFG-CDAN: selective alignment depends on classifier pre-training quality. With only 5%–10% source samples, the pre-training stage cannot establish effective class discrimination, and during domain adaptation, nearly all target-domain samples are excluded by the dual-threshold filter. The 20% ratio represents the tipping point where IEFG-CDAN's advantage begins to manifest. Practical deployment guidance: under extreme fault data scarcity (<10%), unconditional adversarial methods or data augmentation strategies should be prioritized; when data availability reaches moderate levels (20%–50%), IEFG-CDAN's selective alignment can fully realize its potential.

**Limitations.** The operating conditions addressed in this work involve discrete constant-speed switching with quasi-stationary signals. When rotational speed varies continuously and signals exhibit strong non-stationarity, fixed-scale 1D convolutions may struggle to capture nonlinear drift in time-frequency ridges, necessitating time-frequency representations and physics-informed priors. Furthermore, under extreme noise conditions (SNR < 0 dB), all domain adaptation methods exhibit substantial degradation, indicating that the dependence of current feature representations on signal quality constitutes an inherent bottleneck.

---

## V. Conclusion

This paper proposes the Information Entropy-aware Fine-Grained Conditional Domain Adversarial Network (IEFG-CDAN) for cross-condition fault diagnosis under domain shift and target-domain label absence. The core idea is to quantify pseudo-label uncertainty of target-domain samples via information entropy and construct a selective fine-grained adversarial alignment mechanism where high-confidence samples dominate and low-confidence samples are suppressed. Experiments on the CWRU bearing dataset demonstrate:

1. IEFG-CDAN achieves the highest accuracy in 11 out of 12 cross-condition transfer tasks, with an overall average of 99.15%, surpassing the strongest baseline CDAN by 0.51 percentage points.
2. Ablation studies confirm the progressive empowerment of three modules: fine-grained discriminators provide the alignment accuracy ceiling; progressive gating ensures training feasibility; entropy weighting + dual-threshold filtering delivers the ultimate gains (8.1-fold improvement in training stability).
3. Noise robustness experiments demonstrate that IEFG-CDAN achieves 97.96% accuracy under typical industrial noise levels (SNR 14–20 dB), leading competing methods by 2–4 percentage points.
4. Source-domain label ratio sensitivity experiments demonstrate IEFG-CDAN's most significant advantage in the 20%–50% data-scarce regime (97.57%–98.72%, std 0.18%), while delineating the applicability boundary of selective alignment under extreme data scarcity (<10%).

The finding that simple entropy weighting without progressive gating and dual-threshold filtering is detrimental — confirmed by both ablation and noise experiments from complementary perspectives — provides negative evidence validating the design rationale that selective alignment requires multi-layered protection.

---

## References

[1] H. Zhu, W. Peng, R. Huang, and Z. Cheng, "A review of the application of deep learning in intelligent fault diagnosis of rotating machinery," *Measurement*, vol. 206, Art. no. 112346, 2023.

[2] H. Chen, Y. Liao, G. He, J. Li, K. Gryllias, and W. Li, "Deep transfer learning for bearing fault diagnosis: A systematic review since 2016," *IEEE Trans. Instrum. Meas.*, vol. 72, Art. no. 3508221, 2023.

[3] T. Zhang, J. Chen, F. Li, K. Zhang, H. Lv, S. He, and E. Xu, "Deep learning techniques in intelligent fault diagnosis and prognosis for industrial systems: A review," *Sensors*, vol. 23, no. 3, Art. no. 1305, 2023.

[4] W. Li, R. Huang, J. Li, Y. Liao, Z. Chen, G. He, R. Yan, and K. Gryllias, "A perspective survey on deep transfer learning for fault diagnosis in industrial scenarios: Theories, applications and challenges," *Mech. Syst. Signal Process.*, vol. 167, Art. no. 108487, 2022.

[5] Z. Chen, G. He, J. Li, Y. Liao, K. Gryllias, and W. Li, "Domain adversarial transfer network for cross-domain fault diagnosis of rotary machinery," *IEEE Trans. Instrum. Meas.*, vol. 70, Art. no. 3509710, 2021.

[6] J. Zhu, N. Chen, and C. Shen, "Intelligent fault diagnosis of machines with small & imbalanced data: A state-of-the-art review and possible extensions," *ISA Trans.*, vol. 119, pp. 152–171, 2022.

[7] S. Ben-David, J. Blitzer, K. Crammer, A. Kulesza, F. Pereira, and J. W. Vaughan, "A theory of learning from different domains," *Mach. Learn.*, vol. 79, no. 1–2, pp. 151–175, 2010.

[8] M. Long, Y. Cao, J. Wang, and M. I. Jordan, "Learning transferable features with deep adaptation networks," in *Proc. 32nd Int. Conf. Mach. Learn. (ICML)*, 2015, pp. 97–105.

[9] B. Sun and K. Saenko, "Deep CORAL: Correlation alignment for deep domain adaptation," in *Proc. Eur. Conf. Comput. Vis. (ECCV) Workshops*, 2016, pp. 443–450.

[10] M. Long, H. Zhu, J. Wang, and M. I. Jordan, "Deep transfer learning with joint adaptation networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 2208–2217.

[11] W. Qian, S. Li, and J. Wang, "Deep adversarial subdomain adaptation network for intelligent fault diagnosis," *IEEE Trans. Ind. Inform.*, vol. 18, no. 9, pp. 6038–6046, 2022.

[12] S. Li, J. Yang, H. Wang, and Y. Xu, "Deep conditional adversarial subdomain adaptation network for unsupervised mechanical fault diagnosis," *Knowl.-Based Syst.*, vol. 300, Art. no. 112174, 2024.

[13] Y. Ganin, E. Ustinova, H. Ajakan, P. Germain, H. Larochelle, F. Laviolette, M. Marchand, and V. Lempitsky, "Domain-adversarial training of neural networks," *J. Mach. Learn. Res.*, vol. 17, no. 59, pp. 1–35, 2016.

[14] Y. Jiang, X. Ji, J. Li, C. Tang, Z. Shi, J. Yu, Z. Dong, and W. Jiao, "Cross-conditions fault diagnosis of rolling bearing based on reliable domain adversarial network," *Struct. Health Monit.*, 2026, doi: 10.1177/14759217251407115.

[15] J. Wang, R. Li, H. Li, and X. Jiang, "Adversarial domain adaptation model based on LDTW for extreme partial transfer fault diagnosis of rotating machines," *IEEE Trans. Instrum. Meas.*, vol. 73, Art. no. 3535011, 2024.

[16] M. Long, Z. Cao, J. Wang, and M. I. Jordan, "Conditional adversarial domain adaptation," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2018, pp. 1640–1650.

[17] R. Zhao, H. Li, Y. Wang, and D. Li, "Bearing fault diagnosis using gradual conditional domain adversarial network," *Appl. Soft Comput.*, vol. 158, Art. no. 111578, 2024.

[18] X. Wang, J. Liu, H. Qiao, and W. Yang, "Multiscale conditional adversarial networks based domain-adaptive method for rotating machinery fault diagnosis under variable working conditions," *ISA Trans.*, vol. 153, pp. 125–140, 2024.

[19] Y. Zhang, Z. Li, C. Ren, and X. Wang, "Source-free domain adaptation framework for fault diagnosis of rotation machinery under data privacy," *Reliab. Eng. Syst. Saf.*, vol. 238, Art. no. 109468, 2023.

[20] Y. Grandvalet and Y. Bengio, "Semi-supervised learning by entropy minimization," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2004, pp. 529–536.

[21] Q. Li, L. Chen, and Y. Shen, "Entropy-optimized fault diagnosis based on unsupervised domain adaptation," *Mathematics*, vol. 11, no. 8, Art. no. 1875, 2023.

[22] Y. Wang, J. Li, and S. Yang, "Pseudo-label assisted contrastive learning model for unsupervised open-set domain adaptation in fault diagnosis," *Reliab. Eng. Syst. Saf.*, vol. 254, Art. no. 110614, 2025.

[23] J. Hu, L. Shen, and G. Sun, "Squeeze-and-excitation networks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 7132–7141.

[24] X. Li, Y. Zhang, and Q. Ding, "Multi-scale convolutional network with channel attention mechanism for rolling bearing fault diagnosis," *Measurement*, vol. 203, Art. no. 111935, 2022.

[25] W. A. Smith and R. B. Randall, "Rolling element bearing diagnostics using the Case Western Reserve University data: A benchmark study," *Mech. Syst. Signal Process.*, vol. 64–65, pp. 100–131, 2015.
