# Gemini 结构图作图提示词（4 张）

> 用法：把下面每一段（从「Prompt X」标题到该段结束）整体复制粘贴给 Gemini。
> 图中所有文字标签均为英文（SCI 投稿用）。若 Gemini 图像生成把文字渲染乱码，
> 可在每段末尾追加一句：「Please output as editable SVG code instead of a raster image.」

---

## Prompt 1 — 论文总体架构图（IEFG-CDAN overall architecture）

Please draw a clean, publication-quality block diagram for a deep learning method called "IEFG-CDAN" (a domain-adversarial fault diagnosis network). White background, horizontal left-to-right data flow, rounded rectangles for modules, solid arrows with arrowheads for data flow, English labels only. Academic / SCI paper style, no gradients, no shadows.

Layout and components (left to right):

1. Input box: "Vibration signal x" (shape B×1×L).
2. "Feature Extractor G_f (1D-CNN + SE attention)" → outputs "256-D bottleneck feature f". Color this module light blue.
3. From f, two branches go upward and downward:
   - Upper branch: "Classifier G_y (Linear 256→K)" → outputs "softmax p". Color light orange.
   - Lower branch: two parallel discriminator paths, each preceded by a small "GRL" box:
     a. "Global Discriminator D_g" (light green) → "L_global" (light pink box).
     b. "Fine-Grained Discriminator Group {D_k}_{k=1}^{K}" (light green) → "L_fg" (light pink box).
4. From the classifier output p, a side module "Entropy + Dual-Threshold Weighting w" (light yellow) takes p as input and outputs a scalar weight w. Draw an arrow from this module down into the fine-grained discriminator group, labeled "w (detach)".
5. A "Progressive Gating α(epoch)" box (light yellow) outputs two arrows: one labeled "1−α" into the global path, one labeled "α" into the fine-grained path, indicating L_adv = (1−α)L_global + α L_fg.
6. On the far right, a tall box "L_total = L_cls + L_adv + λ_ent·L_ent" (light pink), receiving arrows from L_cls (source classification, drawn from the classifier on source samples), L_global, L_fg.
7. Add a small legend in a corner: light blue = Feature/Classifier, light green = Discriminator (with GRL), light yellow = Weighting/Gating, light pink = Loss.

Keep spacing even, no overlapping boxes, arrows should not cross where avoidable.

---

## Prompt 2 — 特征提取器结构图（Feature extractor）

Please draw a horizontal pipeline block diagram of a 1D-CNN feature extractor for vibration signals. White background, left-to-right flow, rounded rectangles, English labels, SCI paper style. Show the tensor shape (channels × length) under or beside each block.

Pipeline (left to right), each block shows operation and output shape:

1. Input: "Input (B, 1, 1024)".
2. "Conv1d(1→16, k=15, s=1) + BN + ReLU" → "16 × 1010".
3. "Conv1d(16→32, k=3) + BN + ReLU" → "32 × 1008", then "MaxPool1d(k=2, s=2)" → "32 × 504".
4. "Conv1d(32→64, k=3) + BN + ReLU" → "64 × 502".
5. "Conv1d(64→128, k=3) + BN + ReLU" → "128 × 500", then "AdaptiveMaxPool1d(4)" → "128 × 4".
6. A highlighted sub-block (light yellow) labeled "SE Block (channel attention, reduction=16)": inside it show a mini-flow: "Global Avg Pool" → "FC(128→8) + ReLU" → "FC(8→128) + Sigmoid" → "channel reweight ×", applied to the 128×4 feature.
7. "Flatten" → "512".
8. "Linear(512→256) + ReLU + Dropout" → "256-D feature f".

Color the conv blocks light blue, the SE block light yellow, the final FC light orange. Add a one-line caption at the bottom: "AdaptiveMaxPool1d makes the network input-length-agnostic (works for 1024@12kHz and 2048@64kHz)."

---

## Prompt 3 — 细粒度判别器组结构图（Fine-grained discriminator group）

Please draw a block diagram of a fine-grained per-class discriminator group. White background, English labels, SCI paper style.

Layout:
1. Top-left input: "Feature f (256-D)" (light blue). Arrow goes right into a small "GRL" box.
2. After GRL, the signal fans out into K parallel vertical branches (show 5 branches labeled D_1, D_2, D_3, ..., D_K). Each branch is a box (light green) with internal text "FC(256→1024)+ReLU+Drop → FC(1024→1024)+ReLU+Drop → FC(1024→2)". All K boxes are identical and side by side.
3. Above the K branches, draw a long horizontal box (light yellow) labeled "Class probabilities p = [p_1, ..., p_K]  ×  combined weight w". From this box, draw a downward arrow into each D_k branch, labeled "p_k · w" on at least the first and last branch.
4. The output of each D_k is multiplied by (p_k · w) — show a small "×" node on each branch output line.
5. All weighted outputs converge into a summation node "Σ", then an arrow to an output box (light pink) labeled "d_fg = Σ_k p_k · w · D_k(f)  →  L_fg (domain CE loss)".
6. Add a footnote text: "Source samples: w ≡ 1 (label reliable). Target samples: w = exp(−H/T) · w_thresh(m), detached."

Keep the K parallel branches evenly spaced and aligned. Make the "..." branch visually distinct (dashed border) to indicate omitted middle branches.

---

## Prompt 4 — 训练流程图（Training flow）

Please draw a two-part training-flow diagram for the IEFG-CDAN method. White background, English labels, SCI paper style. Use a horizontal timeline at the top and a per-step data-flow below.

Top: a horizontal epoch timeline bar split into 4 colored segments (left to right):
- Segment 1 (epoch 0–49), grey: "Stage 1: Source pre-training — G_f, G_y only, loss L_cls".
- Segment 2 (epoch 50–59), light orange: "Warm-up — global alignment only, α = 0".
- Segment 3 (epoch 60–79), light yellow: "Ramp — α ramps 0 → 1".
- Segment 4 (epoch 80–199), light green: "Stable — full fine-grained alignment, α = 1".
Above the timeline print the formula: "L_adv = (1−α) L_global + α L_fg".

Below the timeline, a per-training-step flowchart (for Stage 2) as rounded boxes connected by arrows:
"Source batch (labeled, 20%) + Target batch (unlabeled)" → "Feature Extractor G_f → feature f" → "Classifier G_y → softmax p" →
two parallel paths:
  - "Source samples → L_cls"
  - "p → Entropy H + max prob m → w = exp(−H/T)·w_thresh (detach)" → "weight on {D_k}"
Then "f → GRL → D_g → L_global" and "f → GRL → {D_k} (weighted by p_k·w) → L_fg" → "Gate by α → L_adv" → "L_total = L_cls + L_adv + λ_ent·L_ent" → "Backprop (GRL flips gradient to G_f)" → loop back to next step.

At the bottom-right, a small separate box: "Inference: only G_f + G_y are kept; discriminators discarded."

Color: feature/classifier path light blue, discriminator path light green, weighting light yellow, losses light pink. Keep arrows clean and non-crossing.
