# CNN Feature Visualization, Parameter Audit & Critical Analysis

| | |
|---|---|
| **Student Name:** Talal Ahmed Tarar | **Registration / Roll No.:** FA23-BAI-031 |
| **Course / Section:** Deep Learning & Computer Vision, Lab 12 / [add section] | **Submission Date:** 27 November 2026 |

All numbers below are taken from the executed notebook `FA23_BAI_031_Lab12.ipynb`. Part I uses NumPy and OpenCV, Part II uses PyTorch.

---

## Part I: Filter Pipeline Implementation & Visualization

### Input image

A steel-and-glass facade (`steel_facade.jpeg`) was loaded as grayscale, resized to 256 x 256 with `INTER_AREA`, and normalized to float32 in [0, 1].

```
Loaded: steel_facade.jpeg | Shape: (256, 256) | Range: [0.00, 1.00]
```

![Input image](input_image.png)

### The five 3 x 3 kernels

| # | Filter | Kernel |
|---|---|---|
| 1 | Horizontal edge (Prewitt) | `[[1,1,1],[0,0,0],[-1,-1,-1]]` |
| 2 | Vertical edge (Sobel) | `[[1,0,-1],[2,0,-2],[1,0,-1]]` |
| 3 | Sharpen | `[[0,-1,0],[-1,5,-1],[0,-1,0]]` |
| 4 | Box blur (3 x 3 mean) | `ones(3,3) / 9` |
| 5 | Emboss | `[[-2,-1,0],[-1,1,1],[0,1,2]]` |

### Pipeline stages

| Stage | Operation | Output size |
|---|---|---|
| A | Raw convolution with `cv2.filter2D`, float32, zero padding (signed values kept) | 256 x 256 |
| B | ReLU, `max(0, x)` | 256 x 256 |
| C | Max pooling 2 x 2, stride 2 on Stage B | 128 x 128 |
| D | Average pooling 2 x 2, stride 2 on Stage B | 128 x 128 |

Implementation notes: `filter2D` computes cross-correlation (the kernel is not flipped), which is the same operation a CNN layer performs. Stage A uses a diverging blue-red scale centered on zero so negative values stay visible. Stages B, C and D share one grayscale range per row (0 to the row's Stage B maximum), so brightness is comparable across the three columns.

### Numerical summary

| Filter | Stage A min | Stage A max | Stage A % negative | Stage B % exactly zero | Stage C mean / max | Stage D mean / max |
|---|---|---|---|---|---|---|
| 1. Horizontal edge | -2.93 | 2.48 | 54.9% | 55.5% | 0.2774 / 2.48 | 0.1724 / 1.93 |
| 2. Vertical edge | -3.58 | 3.86 | 56.0% | 58.9% | 0.3782 / 3.86 | 0.2227 / 3.64 |
| 3. Sharpen | -1.57 | 2.89 | 27.7% | 27.8% | 0.6195 / 2.89 | 0.3812 / 1.79 |
| 4. Box blur | 0.00 | 0.99 | 0.0% | 0.0% | 0.3614 / 0.99 | 0.3169 / 0.96 |
| 5. Emboss | -2.77 | 4.35 | 29.5% | 29.5% | 0.7718 / 4.35 | 0.5083 / 2.94 |

### Unified 5 x 4 visualization grid

Rows are the five filters, columns are Stages A to D, each panel has its own colorbar.

![5 x 4 grid](cnn_5x4_grid_steel_facade.png)

What the grid shows:

- **Row 1 (horizontal):** Stage A contains alternating red and blue horizontal bands. Red bands are positive responses, blue bands are negative. Vertical structure such as window frames is almost invisible.
- **Row 2 (vertical):** The same red/blue pairing appears as vertical stripes. Horizontal structure disappears.
- **Row 3 (sharpen):** The grid of mullions is visible in both polarities, mostly positive, with the original texture still present.
- **Row 4 (blur):** Stage A and Stage B are identical, because every kernel weight is positive and the input is non-negative.
- **Row 5 (emboss):** A directional, relief-like response. Edges facing one direction are bright and the opposite direction is negative.

---

## Part II: Architectural Comparison & Parameter Audit

Both models take a 32 x 32 x 3 input and follow the pattern Conv1 -> ReLU -> Pool -> Conv2 -> ReLU -> Pool -> Global Average Pooling -> Dense(10). Convolutions use stride 1 and no padding.

### Hand calculation

Formula: parameters per conv layer = (Kh x Kw x Cin + 1) x Cout. The Dense layer uses (inputs + 1) x outputs.

**Model A (3 x 3 kernels, MaxPool 2 x 2)**

- Conv1: (3 x 3 x 3 + 1) x 5 = 28 x 5 = **140**
- Conv2: (3 x 3 x 5 + 1) x 10 = 46 x 10 = **460**
- Dense: (10 + 1) x 10 = **110**
- Pooling, ReLU, GAP: 0
- **Total = 140 + 460 + 110 = 710**

Shape trace: 32 x 32 x 3 -> Conv1 30 x 30 x 5 -> Pool 15 x 15 x 5 -> Conv2 13 x 13 x 10 -> Pool 6 x 6 x 10 -> GAP 1 x 1 x 10 -> Dense 10.

**Model B (5 x 5 kernels, AvgPool 2 x 2)**

- Conv1: (5 x 5 x 3 + 1) x 5 = 76 x 5 = **380**
- Conv2: (5 x 5 x 5 + 1) x 10 = 126 x 10 = **1,260**
- Dense: (10 + 1) x 10 = **110**
- Pooling, ReLU, GAP: 0
- **Total = 380 + 1,260 + 110 = 1,750**

Shape trace: 32 x 32 x 3 -> Conv1 28 x 28 x 5 -> Pool 14 x 14 x 5 -> Conv2 10 x 10 x 10 -> Pool 5 x 5 x 10 -> GAP 1 x 1 x 10 -> Dense 10.

### Framework summary output (PyTorch)

```
========================================================================
Model A (Standard): 3x3 Kernels + MaxPool 2x2 (stride 2)
========================================================================
Layer (Name)             | Output Shape           | Trainable Params
------------------------------------------------------------------------
conv1                    | [1, 5, 30, 30]         |              140
relu1                    | [1, 5, 30, 30]         |                0
pool1                    | [1, 5, 15, 15]         |                0
conv2                    | [1, 10, 13, 13]        |              460
relu2                    | [1, 10, 13, 13]        |                0
pool2                    | [1, 10, 6, 6]          |                0
gap                      | [1, 10, 1, 1]          |                0
flatten                  | [1, 10]                |                0
fc                       | [1, 10]                |              110
------------------------------------------------------------------------
Total Trainable Parameters                        |              710

========================================================================
Model B (Large Kernel): 5x5 Kernels + AvgPool 2x2 (stride 2)
========================================================================
Layer (Name)             | Output Shape           | Trainable Params
------------------------------------------------------------------------
conv1                    | [1, 5, 28, 28]         |              380
relu1                    | [1, 5, 28, 28]         |                0
pool1                    | [1, 5, 14, 14]         |                0
conv2                    | [1, 10, 10, 10]        |            1,260
relu2                    | [1, 10, 10, 10]        |                0
pool2                    | [1, 10, 5, 5]          |                0
gap                      | [1, 10, 1, 1]          |                0
flatten                  | [1, 10]                |                0
fc                       | [1, 10]                |              110
------------------------------------------------------------------------
Total Trainable Parameters                        |            1,750

Audit Verification -> Model A: 710 | Model B: 1750 | Increase: +146.48%
```

### Audit table

| Model Configuration | Conv Architecture | Kernel Size | Pooling Type | Manual Count | Code Output |
|---|---|---|---|---|---|
| Model A (Standard) | Conv1: 5 filters, Conv2: 10 filters | 3 x 3 | Max Pooling (2 x 2, stride 2) | 710 (conv only: 600) | 710 |
| Model B (Large Kernel) | Conv1: 5 filters, Conv2: 10 filters | 5 x 5 | Avg Pooling (2 x 2, stride 2) | 1,750 (conv only: 1,640) | 1,750 |

The manual and code counts match exactly for both models. The Dense layer adds the same 110 parameters to each, and pooling and ReLU add none.

---

## Part III: Critical Thinking & Viva Defense Questions

### Question 1: The ReLU "blackout" effect and activation alternatives

**Which regions went black.** In Row 1 (horizontal) and Row 2 (vertical), Stage A shows red and blue bands side by side. In Stage B only the red bands survive as bright lines. The blue bands, and also the large flat areas that appear pale gray in Stage A (values near zero), become black.

Numerically, 54.9% of the Horizontal Edge map and 56.0% of the Vertical Edge map were negative in Stage A. After ReLU, 55.5% and 58.9% of the pixels are exactly zero. The small extra margin comes from perfectly uniform regions that produced an output of exactly 0.

**Why those values were negative.** The kernels are signed differences, and `filter2D` does not flip them:

- The Prewitt horizontal kernel computes (sum of the top row) minus (sum of the bottom row). The result is positive when the pixels above are brighter than the pixels below, and negative when the pixels above are darker.
- The Sobel vertical kernel computes (left column) minus (right column). It is positive for bright-to-dark going left to right, and negative for dark-to-bright.

A bright mullion or frame bar has two edges, one of each polarity. The kernel gives a positive response on one side and a negative response on the other, so ReLU removes the second one. This is why the lines in Stage B look thinner and sparser than in Stage A, and why roughly half the edge information is gone. Flat regions give a response near zero because the kernel weights sum to zero.

**Leaky ReLU (alpha = 0.1).** The function is f(x) = x for x >= 0 and 0.1x for x < 0.

- Mathematically, the negative lobes are kept at 10% strength. For the Horizontal Edge map the minimum changes from 0 to -0.293, and for the Vertical Edge map to -0.358.
- Visually, the blue bands would no longer be black. They would appear as faint ghost lines next to the bright ones, so both edge polarities remain visible and the map is no longer sparse.
- The gradient is 0.1 instead of 0 for negative inputs, which prevents dead neurons.

**Sigmoid.** The function is sigma(x) = 1 / (1 + e^(-x)).

- Mathematically, every value is squashed into (0, 1). The Horizontal Edge range [-2.93, 2.48] becomes about [0.051, 0.923], and the Vertical Edge range [-3.58, 3.86] becomes about [0.027, 0.979].
- Visually, a value of 0 maps to 0.5, so the flat background that was black under ReLU would turn mid-gray. Strong negative edges become dark but not black, and strong positive edges become near white. The image looks washed out with low contrast between background and edges.
- Sigmoid is not zero-centered, never gives exact zeros (so no sparsity), and its gradient is at most 0.25, which causes vanishing gradients in deep networks.

### Question 2: Max pooling vs. average pooling information retention

**Evidence from the grid.** Stage C and Stage D in the Sharpen and edge rows come from the same Stage B input, so any difference is caused by pooling alone.

| Row | Stage C (max) mean / peak | Stage D (avg) mean / peak | Avg as % of max (mean) | Peak drop |
|---|---|---|---|---|
| Horizontal edge | 0.2774 / 2.48 | 0.1724 / 1.93 | 62% | 22% |
| Vertical edge | 0.3782 / 3.86 | 0.2227 / 3.64 | 59% | 6% |
| Sharpen | 0.6195 / 2.89 | 0.3812 / 1.79 | 62% | 38% |
| Box blur | 0.3614 / 0.99 | 0.3169 / 0.96 | 88% | 3% |

**Features preserved by max pooling.** The thin, one or two pixel wide bright lines (window frames, mullion edges, sharpened corners) stay at full brightness in Stage C. In Stage D the same lines are dimmer and softer, because a 2 x 2 window that holds one strong pixel and three near-zero pixels averages to about a quarter of the peak. The effect is largest on Sharpen, where the peak drops from 2.89 to 1.79, and smallest on the blur row, where the map is already smooth and both operations give nearly the same result (88% and a 3% peak drop). Fine texture seen in the Sharpen row (small dashes between the main grid lines) is clearly visible in Stage C and mostly faded in Stage D.

**Dark ink on a white background (pixel values near 255).** Average pooling preserves the strokes better. A 2 x 2 window covering a stroke contains a mix of dark ink and white paper. Max pooling picks the brightest value, which is the white background, so thin strokes are erased or heavily eroded. Average pooling keeps a gray value that reflects the ink and so retains the stroke. The reverse holds when the signal is bright on a dark background, or when pooling is applied to post-ReLU edge responses (as in this lab), where the feature is the large value and max pooling is the better choice. In practice, text recognition often inverts the image first so that ink is the high value.

### Question 3: Parameter explosion & receptive field equivalence

**Percentage increase.**

(1,750 - 710) / 710 x 100 = 1,040 / 710 x 100 = **146.48%**

All of the 1,040 extra parameters come from the convolutions (conv1 +240, conv2 +800). The Dense layer is unchanged. If only the conv layers are compared, the increase is (1,640 - 600) / 600 = 173.33%.

**Receptive field equivalence.** A single 5 x 5 layer sees a 5 x 5 region. Stacking 3 x 3 layers grows the receptive field by 2 per layer (3, then 5), so **two stacked 3 x 3 layers** give exactly the same 5 x 5 receptive field.

**Parameter saving.** For C input and C output channels, ignoring biases:

- One 5 x 5 layer: 25 C^2 weights
- Two 3 x 3 layers: 2 x 9 C^2 = 18 C^2 weights
- Saving: 7 C^2, which is **28%**

For this lab's specific channel counts the picture is different, so the exact numbers should be stated carefully. Replacing each 5 x 5 layer with two 3 x 3 layers, with the intermediate width set equal to the layer's output channels:

| Layer | One 5 x 5 | Two 3 x 3 | Difference |
|---|---|---|---|
| Conv1 (3 -> 5) | 380 | (27 + 1) x 5 + (45 + 1) x 5 = 140 + 230 = 370 | saves 10 |
| Conv2 (5 -> 10) | 1,260 | (45 + 1) x 10 + (90 + 1) x 10 = 460 + 910 = 1,370 | costs 110 |

So with these tiny and unequal channel counts the stack is not smaller overall, and the 28% saving applies when input and output channel counts are equal and reasonably large. Even so, the stacked version gives an extra ReLU (more non-linearity) and fewer multiply-accumulates per layer in the general case, which is the main reason architectures such as VGG prefer stacked 3 x 3 convolutions.

### Question 4: Operation commutativity (order invariance)

**Claim.** Conv -> ReLU -> MaxPool and Conv -> MaxPool -> ReLU give **identical** outputs.

**Proof.** ReLU is a monotonically non-decreasing function. For any monotonically non-decreasing f, f(max(x1, ..., xn)) = max(f(x1), ..., f(xn)), since the largest input is mapped to the largest output. Therefore ReLU(MaxPool(x)) = MaxPool(ReLU(x)).

**Worked example (2 x 2 patch with negatives).**

Patch P = [[-3, 2], [5, -1]]

- Order 1, ReLU then MaxPool: ReLU(P) = [[0, 2], [5, 0]], MaxPool = max(0, 2, 5, 0) = **5**
- Order 2, MaxPool then ReLU: MaxPool(P) = max(-3, 2, 5, -1) = 5, ReLU(5) = **5**

All-negative patch Q = [[-4, -2], [-1, -3]]

- Order 1: ReLU(Q) = [[0, 0], [0, 0]], MaxPool = **0**
- Order 2: MaxPool(Q) = -1, ReLU(-1) = **0**

Both orders agree. (I also checked this with 10,000 random patches in code and the results were identical every time.)

**Efficiency implication.** With MaxPool first, ReLU is applied only to the pooled tensor. A 2 x 2 pool with stride 2 keeps 1 value out of every 4, so ReLU runs on 75% fewer elements, with the same result. The order is therefore free to choose for speed, and MaxPool -> ReLU is cheaper.

**Contrast with average pooling.** The same swap is *not* safe for average pooling, because averaging is not a max or min and ReLU is non-linear. Using P above: ReLU then AvgPool gives (0 + 2 + 5 + 0) / 4 = 1.75, while AvgPool then ReLU gives ReLU(0.75) = 0.75. Different results. This matters for Model B, which uses average pooling.

### Question 5: Diagnosing filter redundancy (debugging scenario)

**Root cause 1: symmetric or poorly scaled weight initialization.**
If all filters start with identical weights (for example all zeros or one constant), they receive identical gradients on every step, so they stay identical for the whole of training. Even with random but badly scaled values (too small), the filters can remain very similar early on and the gradient signal does not separate them.
*Fix:* initialize with random weights from a scheme matched to the activation, such as He/Kaiming initialization for ReLU (`nn.init.kaiming_normal_`). This breaks the symmetry so each filter begins in a different direction.

**Root cause 2: learning rate too high, causing dead ReLUs.**
A large learning rate pushes the biases and weights so far negative that the pre-activation is below zero for every input. ReLU then outputs 0 and its gradient is 0, so the filter never recovers. When several filters die, the surviving feature maps look the same (all black, or all driven by the same few active pixels). This is the same blackout effect seen in Question 1, but applied to the whole map.
*Fix:* lower the learning rate (or use a warmup and decay schedule, or Adam with about 1e-3), and optionally switch to Leaky ReLU (alpha = 0.01 to 0.1) so negative inputs still pass a small gradient. Adding batch normalization before the activation also keeps the pre-activations centered near zero.

**How to confirm the diagnosis.** Print the fraction of exactly-zero activations per filter (near 100% indicates dead ReLUs), and check the pairwise cosine similarity between the flattened filter weights (values near 1.0 indicate collapse from symmetric initialization).

---

## Files

- `FA23_BAI_031_Lab12.ipynb`: source notebook
- `cnn_5x4_grid_steel_facade.png`: the 5 x 4 visualization grid
- `input_image.png`: the input image used in Part I
