# Sparse-View CT Reconstruction (CGLS + Total Variation)

A MATLAB/Octave reconstruction algorithm for **sparse-view computed tomography**: recovering an $N \times N$ cross-section image from only a few X-ray projection angles, with noisy measurements.

![Reconstructions](results/reconstructions.png)

*Reconstructions of a Shepp-Logan phantom, from left to right: 64×64 from 90 angles, 128×128 from 60 angles, 128×128 from only 20 angles, 256×256 from 30 angles.*

## The problem

The measurements (the sinogram $\mathbf{b}$) are modeled as

$$
\mathbf{b} = A\mathbf{x} + \boldsymbol{\eta}
$$

where $\mathbf{x}$ is the flattened image ($N^2$ unknowns), $A$ is the projection operator and $\boldsymbol{\eta}$ is Gaussian noise with standard deviation $\sigma$.

With few angles, there are far fewer measurements $m$ than unknowns, so the system is underdetermined and ill-conditioned: infinitely many images fit the data, and solving it naively amplifies the noise. The matrix $A$ is never formed explicitly. It is only available through two functions, `forward_op` ($A\mathbf{x}$) and `adjoint_op` ($A^\top\mathbf{b}$).

## Approach

The algorithm alternates between **fitting the measurements** and **removing noise**, and adapts its parameters to how underdetermined the problem is.

### 1. Choosing parameters from the measurement ratio

It computes $\text{ratio} = m / N^2$ and picks the number of iterations and the TV strength based on it:

| Ratio | Case | CGLS iterations | TV $\lambda$ | Outer loops |
|---|---|---|---|---|
| $\ge 1$ | overdetermined | 50 | 0.005 | 1 |
| $\ge 0.5$ | slightly underdetermined | 15 | 0.02 | 3 |
| $\ge 0.18$ | very underdetermined | 10 | 0.025 | 20 |
| $< 0.18$ | very underdetermined, large | 12 | 0.025 | 22 |

The fewer the measurements, the more the result relies on regularization, so it runs more outer loops with fewer CGLS steps in each.

### 2. CGLS with the discrepancy principle

Each outer loop runs **CGLS** (Conjugate Gradient on the normal equations $A^\top A\mathbf{x} = A^\top\mathbf{b}$), using only `forward_op` and `adjoint_op`. It continues from the current image instead of starting from zero.

Iterative methods are **semi-convergent**: early iterations recover the structure, later ones start fitting the noise. To stop at the right moment, the loop uses the **discrepancy principle**: it stops when the residual reaches the expected noise level

$$
\|A\mathbf{x}_k - \mathbf{b}\| \le \delta = \sqrt{m}\,\sigma
$$

### 3. Box constraint

After every step, pixel values are clipped to the known intensity range $[x_{\min}, x_{\max}]$. This removes physically impossible values and many of the streak artifacts.

### 4. Detecting the image type

After the first loop, the algorithm looks at the gradient of the image and counts the fraction of "flat" pixels. If it's large, the image is treated as **piecewise-constant** (sharp edges, flat regions). Otherwise it's treated as **smooth** (gradual intensity changes). The threshold is stricter when there are very few measurements.

### 5. Total Variation denoising

Between CGLS runs, `tv_denoise` applies **Total Variation** regularization, which removes noise while keeping edges sharp. It minimizes

$$
\frac{1}{2}\|\mathbf{x} - \mathbf{x}_0\|^2 + \lambda_{TV}\,\mathrm{TV}(\mathbf{x})
$$

by gradient descent (step $dt = 0.08$). The TV gradient is computed with finite differences: the image gradient is normalized (with a small $\varepsilon$ to avoid dividing by zero) and its divergence is the update direction. Smooth images get half the TV strength, so their gradients don't turn into flat steps.

### 6. Final refinement

A few last CGLS iterations (15, 5 or 3, depending on the ratio) bring back fine details that the denoising may have softened, followed by a final clip to the intensity range.

## Results

| Image | Angles | Noise $\sigma$ | PSNR | SSIM | Runtime |
|---|---|---|---|---|---|
| 64×64 | 90 | 0.01 | 46.99 dB | 0.9915 | 1.0 s |
| 128×128 | 60 | 0.03 | 31.10 dB | 0.8863 | 1.3 s |
| 128×128 | 20 | 0.06 | 28.41 dB | 0.9027 | 1.8 s |
| 256×256 | 30 | 0.10 | 32.16 dB | 0.9468 | 8.9 s |

All of them run well under 2 minutes on a single thread.

## Usage

```matlab
[x, info] = reconstruct(prob);
```

`prob` is a struct with:

| Field | Meaning |
|---|---|
| `b` | sinogram, as a column vector of length `length(angles) * n_det` |
| `N` | image size (the image is N×N) |
| `angles` | projection angles, in radians |
| `n_det` | number of detector elements per angle |
| `sigma` | noise standard deviation |
| `x_min`, `x_max` | intensity range of the image (optional, default 0 and 1) |

It returns the N×N image `x` and `info.iters`, the number of CGLS iterations.

**Note:** the projection operators `forward_op(x, angles, N, n_det)` and `adjoint_op(b, angles, N, n_det)` are not included in this repository. Any parallel-beam projector and its adjoint with these signatures can be used.

## Constraints

The solution only uses basic array operations and linear algebra (`norm`, `diff`, matrix-vector products). It doesn't use built-in iterative solvers (`pcg`, `lsqr`, ...), matrix decompositions (`svd`, `eig`), CT functions (`radon`, `iradon`) or any toolbox, and it never forms $A$ or $A^\top A$ explicitly.
