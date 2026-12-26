// Composite ops: each is defined by its decomposition into simpler ops, which is what it
// computes and what its kernels must give (see `decompose` in ops/registry.js). Their gradients
// use only their inputs and outputs, never values from inside the decomposition, so that a
// kernel can skip those values and the backward pass does not keep them. Three more are defined
// with the rest of quantization in ops/definitions/quantize.js: fakeQuantize, dequantize and
// quantizedMatmul.
// See "Op registry" in docs/plans/2026-11-27-core-architecture.md.

import "./softmax.js";
import "./elementwise.js";
import "./activations.js";
import "./normalize.js";
import "./layer-ops.js";
import "./matmul-transposed.js";
import "./einsum.js";
import "./max-grad.js";
import "./index-max-grad.js";
import "./attention.js";
import "./attention-grad.js";
import "./attention-dropout.js";
import "./recurrent.js";
import "./recurrent-grad.js";
import "./arrange.js";
import "./pad.js";
import "./one-hot.js";
import "./class-value.js";
import "./reduce.js";
import "./random.js";
import "./conv3d.js";
import "./pool.js";
import "./pool-grad.js";
import "./resize.js";
import "./space-depth.js";
import "./sort.js";
