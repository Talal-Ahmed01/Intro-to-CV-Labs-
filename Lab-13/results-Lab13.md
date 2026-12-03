# Lab 13: Vision Transformer (ViT) vs. CNN — Results

**Talal Ahmed Tarar -- FA23-BAI-031**

| | |
|---|---|
| Personal digits | d1 = 3, d2 = 1 |
| Random seed | (d1 × 10) + d2 = **31** |
| Dataset | 4-class CIFAR-10 subset (airplane, automobile, bird, cat) — 2,000 train / 500 test |
| Hardware | Google Colab, Tesla T4 GPU |

Full code, training logs and plots are in the notebook [`FA23_BAI_031_Lab13.ipynb`](FA23_BAI_031_Lab13.ipynb).

---

## Part 1: Coding & Empirical Comparison

### Model configuration

- **Model A (CNN):** 3 × (Conv2D 3×3 → ReLU → MaxPool 2×2) with 32 → 64 → 128 channels, then Flatten → Linear(2048 → 4)
- **Model B (Mini-ViT):** 4×4 patches (64 tokens), embedding dim D = 32, learnable [CLS] token and positional embeddings, 2 Transformer encoder blocks, 2 attention heads, MLP hidden size 64
- **Training:** 10 epochs, Adam (lr = 1e-3), batch size 64, cross-entropy loss
- **Corrupted test set:** each test image is split into a 4 × 4 grid of 16 blocks (8 × 8 px), and the blocks are randomly permuted

### Results table

| Evaluation Metric / Experimental Condition | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 101,444 | 20,964 |
| Training Time (10 Epochs) | 3.91 s | 2.58 s |
| Accuracy on Original Test Set (%) | 78.20 | 68.40 |
| Accuracy on Patch-Shuffled Test Set (%) | 48.20 | 64.60 |
| Accuracy Drop (Δ%) | 30.00 | 3.80 |

### Training progress

| Epoch | CNN train acc (%) | CNN test acc (%) | ViT train acc (%) | ViT test acc (%) |
|---|---|---|---|---|
| 1 | 52.25 | 62.60 | 43.45 | 54.00 |
| 2 | 66.75 | 70.40 | 52.75 | 57.40 |
| 3 | 73.60 | 71.20 | 56.80 | 57.40 |
| 4 | 75.05 | 75.40 | 58.70 | 61.80 |
| 5 | 77.75 | 74.80 | 60.95 | 62.20 |
| 6 | 80.60 | 74.60 | 61.45 | 62.20 |
| 7 | 82.20 | 73.60 | 64.20 | 65.80 |
| 8 | 83.50 | 76.40 | 66.20 | 64.80 |
| 9 | 87.40 | 76.40 | 64.60 | 66.40 |
| 10 | 88.85 | 78.20 | 67.70 | 68.40 |

### Observations

1. **Clean accuracy:** the CNN beats the Mini-ViT by 9.8 points (78.2% vs. 68.4%). The ViT underfits (67.7% training accuracy vs. 88.9% for the CNN), because built-in locality and weight sharing let the CNN learn faster from only 2,000 images.
2. **Patch shuffling:** the CNN loses 30.0 points (to 48.2%, still above the 25% chance level), while the Mini-ViT loses only 3.8 points. The CNN's `Flatten → Linear` head ties each weight to a fixed spatial position, so moving blocks sends features to the wrong weights.
3. **Why the ViT is robust here:** the 8 × 8 shuffle blocks line up with the 4 × 4 patch grid, so every patch token keeps its content and only its position changes. The positional embeddings learned from 2,000 images are weak, so the ViT behaves like a "bag of patches."
4. **Cost:** the Mini-ViT has about 4.8× fewer parameters and trained about 1.5× faster.

---

## Part 2: Analytical Trace (d1 = 3, d2 = 1)

Patches: x1 = [3 0], x2 = [0 1], x3 = [1 1]

### 1. Linear projection & positional encoding

With E = [[1, 1], [2, 0]] and zᵢ = xᵢE:

- z1 = [3·1 + 0·2, 3·1 + 0·0] = **[3 3]**
- z2 = [0·1 + 1·2, 0·1 + 1·0] = **[2 0]**
- z3 = [1·1 + 1·2, 1·1 + 1·0] = **[3 1]**

Prepend z0 = [1 0] and add E_pos:

```
       [1 0]   [0 0]     [1 0]
Z0  =  [3 3] + [1 0]  =  [4 3]
       [2 0]   [0 1]     [2 1]
       [3 1]   [1 1]     [4 2]
```

### 2. Scaled self-attention score matrix

- Q = Z0·W_Q = Z0·I = [[1, 0], [4, 3], [2, 1], [4, 2]]  (4 × 2)
- K = Z0·W_K = [[1, 0], [4, 0], [2, 0], [4, 0]]  (4 × 2)
- Kᵀ = [[1, 4, 2, 4], [0, 0, 0, 0]]  (2 × 4)

QKᵀ is (4 × 2)(2 × 4) = 4 × 4. Each entry is (row i of Q) · (column j of Kᵀ). For example, row P1: 4·1 + 3·0 = 4, 4·4 + 3·0 = 16, 4·2 + 3·0 = 8, 4·4 + 3·0 = 16.

```
         [ 1   4   2   4]
QKᵀ  =   [ 4  16   8  16]
         [ 2   8   4   8]
         [ 4  16   8  16]
```

S = QKᵀ / √2 (√2 ≈ 1.4142):

```
       [0.71   2.83   1.41   2.83]
S  =   [2.83  11.31   5.66  11.31]
       [1.41   5.66   2.83   5.66]
       [2.83  11.31   5.66  11.31]
```

### 3. Positional permutation analysis

With row 2 of E_pos = [0 1] and row 3 = [1 0]:

```
        [1 0]   [0 0]     [1 0]
Z0' =   [3 3] + [0 1]  =  [3 4]
        [2 0]   [1 0]     [3 0]
        [3 1]   [1 1]     [4 2]
```

Kᵀ' = [[1, 3, 3, 4], [0, 0, 0, 0]], so:

```
        [0.71  2.12  2.12  2.83]
S'  =   [2.12  6.36  6.36  8.49]
        [2.12  6.36  6.36  8.49]
        [2.83  8.49  8.49 11.31]
```

**[CLS] row:** [0.71, 2.83, 1.41, 2.83] → [0.71, 2.12, 2.12, 2.83]

Although the patch contents are unchanged, the [CLS] score for Patch 1 falls from 2.83 to 2.12 and for Patch 2 rises from 1.41 to 2.12, so both now receive equal attention. This happens because W_K keeps only the first dimension, and the swap moved E_pos's "+1" in that dimension from Patch 1 to Patch 2. The scores for [CLS] itself and Patch 3 are unchanged. Positional embeddings therefore control where [CLS] attends, which is the only way a ViT can tell spatial order apart.

---

## Part 3: Conceptual Analysis

### Q1. The Inductive Bias Trap

In theory, the CNN's local receptive fields learn textures that survive shuffling, while the ViT's global attention and positional embeddings rely on overall shape, so the ViT should drop more. In this experiment the opposite happened: the CNN dropped 30.0% and the ViT only 3.8%. The CNN's Flatten→Linear head ties weights to fixed positions, so shuffling sends features to the wrong weights. Its local filters still detect textures, so it stays above chance (48.2%). The 8×8 shuffle blocks line up with the ViT's 4×4 patches, so the tokens are unchanged. Positional embeddings learned from 2,000 images are weak, so the ViT acts like a "bag of patches" and ignores the new order.

### Q2. Small-Data Regime Bottleneck

A ViT has almost no built-in image assumptions, so it must learn spatial relationships from data. That needs millions of images, and with only 2,000 it underfits (68.4% vs. the CNN's 78.2%). CNNs have two biases built in:

1. **Locality:** small kernels look only at neighbouring pixels.
2. **Translation equivariance:** the same weights are shared across all positions.

### Q3. Ablating Positional Embeddings (E_pos = 0)

Without positional embeddings, the ViT is **permutation-equivariant**: Encoder(PZ) = P·Encoder(Z), where P is a permutation matrix.

Proof: softmax(PZW_Q W_Kᵀ ZᵀPᵀ / √d) · PZW_V = P · softmax(ZW_Q W_Kᵀ Zᵀ / √d) · ZW_V, because PᵀP = I.

So the [CLS] output is **permutation-invariant**: the model treats the patches as an unordered **set**, not an ordered sequence.

### Q4. Quadratic Memory Scaling

- Tokens at 64 × 64: (64/4) × (64/4) = 16 × 16 = **256**
- The attention matrix has N² entries. Before: 64² = 4,096. After: 256² = 65,536.
- Factor = 65,536 / 4,096 = **16×**. Doubling the resolution gives 4× the tokens, and squaring gives 4² = 16× the entries.
