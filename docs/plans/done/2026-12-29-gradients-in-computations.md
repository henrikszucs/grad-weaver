# Plan: Gradients in a Computation

**Status:** done (2026-12-29): every step, [what was found](#what-was-found-2026-12-29) below; open questions 1 and 3 are answered by later plans ([a model in a Computation](2026-12-30-models-in-computations.md); [a training loop of one's own over a model](2026-12-30-training-loops-over-models.md), for a model's weights), the others stay the owner's. The owner chose this plan on 2026-12-29, after [eager ops](2026-12-28-eager-ops.md), as the next piece of development, and to carry it through; the [decisions](#decisions-proposed) stood as proposed. `ops.gradients(target, sources)` in a Computation's `call()` takes gradients on every backend, the example `examples/getting-started/15-gradients.mjs` trains a network with it, and the documents say so. It answers the eager ops' [open question 2](2026-12-28-eager-ops.md#open-questions).
**Date:** 2026-12-29
**Related:** [eager ops](2026-12-28-eager-ops.md) (open question 2, and "Not in this plan": gradients outside a model); [core architecture](../2026-11-27-core-architecture.md) ("Automatic differentiation"; open question 2, eager mode).

## Goal

Gradients of a scalar with respect to values of a Computation, computed in its own step: `ops.gradients(target, sources)` in its `call()`. They serve:

- **Training loops of one's own.** A network written as a function of its weights trains without a model. One step holds the forward pass, the gradients and the update, and the weights stay on the GPU between steps.
- **The gradient of a function with respect to its inputs.** Examples are a saliency map of a network written so, an input optimized against a fixed function, and the derivatives of a physics problem.
- **Second derivatives where the ops allow:** a Hessian-vector product, or a curvature. Gradients are taken of gradients.

```js
// Linear regression by gradient descent: one step per run, the weights never leaving the resource.
using train = new gw.ops.Computation({
    "call": (ops, w, b, x, y, rate) => {
        const loss = ops.reduceMean(ops.square(ops.sub(ops.add(ops.matmul(x, w), b), y)));
        const [dw, db] = ops.gradients(loss, [w, b]);
        return [loss, ops.sub(w, ops.mul(dw, rate)), ops.sub(b, ops.mul(db, rate))];
    }
});
const [loss, nextW, nextB] = await train.run([w, b, x, y, 0.1]);
```

**Done when:**

- In a Computation's `call()`, `ops.gradients` gives the gradients of a scalar with respect to any of its float values, on every backend:
    - on the CPU they are the interpreter's, bit for bit (the same graph, run by it), and within 1e-6 of central differences in float64;
    - on a GPU they are within float32 of the CPU's.
- Gradients of gradients work where every op on the way has a gradient rule or a decomposition (every built-in op has one). They are checked against central differences.
- A training loop written as one Computation per step trains a small network on every backend. Its step is measured beside the same network's `fit()` step.
- The declarations, the documents, the website and an example show it.

## What exists

- **Autodiff works on any graph.** `gradients(graph, ops, target, sources)` (`src/core/compiler/autodiff.js`) emits the backward pass into the graph as ops of the registry, so it runs wherever the graph runs. A model's training step is built with it (`variableGradients()`, `src/model/build/phases.js`), with the reads of the trainable variables as its sources. It gives null for a source that the target does not reach. A gradient of a packed dtype is kept in the native float that dtype widens to (bfloat16's in float32), never rounded to the dtype's few values.
- **Every op can be differentiated.** Every op that takes inputs has a gradient rule or a decomposition (`tests/unit/ops/autodiff.test.js` checks it). A gradient is built of ops of the registry, so gradients of gradients need nothing new from the ops.
- **A Computation** (`src/ops/eager/`, [the eager ops' plan](2026-12-28-eager-ops.md)):
    - its `call()` emits its ops into a new graph for each signature, through an op builder (`createBuilder()`, frozen);
    - its step is an `Executable` of that graph: on the CPU the interpreter's results, bit for bit;
    - its `call()` may not make inputs, nor read or assign variables.
- **Nothing public takes gradients outside a model's training.** `fit()` differentiates a model's losses with respect to its trainable variables, and nothing else.

## Design

### `ops.gradients`

`ops.gradients(target, sources)` in a Computation's `call()` returns an array, a gradient for each source:

- **`target`:** a scalar of a float dtype made in the call: a loss, a sum, a mean, a single value picked out.
- **`sources`:** an array of the call's values of a float dtype: its inputs, or values made from them. A number given to `run()` is an input of "float32", so it can be a source too.
- **Each gradient** has its source's shape, and its source's dtype. A packed float (bfloat16, FP8, FP4) gives the native float it widens to, as a model's gradients are kept.
- **A source that the target does not reach** gets zeros. So a step's results are always tensors ([decision 3](#decisions-proposed)).
- **Several calls** may be made in one `call()`, each emitting a backward pass from its target. A call on values that are gradients gives second derivatives.
- **It refuses, with a `TypeError`:**
    - a target that is not a scalar of a float dtype (the message points to `ops.reduceSum` and `ops.reduceMean`);
    - sources that are not an array;
    - a source of an integer or bool dtype;
    - a value that the call did not make.

### The step

- **The gradients are values of the call's graph like any other.** The step computes them with the rest, fused as a model's backward pass is. `call()` may return them, or use them: an update of the weights in the same step, a norm to clip by, the input of a second `ops.gradients`. `run()` resolves to what `call()` gives, as before.
- **On the CPU**, the results are the interpreter's, bit for bit, since it runs the same graph. **On a GPU**, the backward pass runs as a model's does, with the same kernels.
- **Signatures are unchanged.** The gradients are part of what `call()` emits.

### A training loop

```js
// A network of two layers, its weights tensors on the resource, trained by Adam written in the step.
using step = new gw.ops.Computation({
    "call": (ops, x, y, rate, time, ...state) => {
        const weights = state.slice(0, 4);
        const [w1, b1, w2, b2] = weights;
        const hidden = ops.tanh(ops.add(ops.matmul(x, w1), b1));
        const loss = ops.reduceMean(ops.square(ops.sub(ops.add(ops.matmul(hidden, w2), b2), y)));
        const gradients = ops.gradients(loss, weights);
        // Adam: the first and second moments of each weight are inputs and results too.
        const updated = weights.map((w, k) => adam(ops, w, gradients[k], state[4 + k], state[8 + k], rate, time));
        return [loss, ...updated.flat()];
    }
});
```

- **The weights and the optimizer's state are tensors** that each step gives anew. The loop frees the old ones, as the Mandelbrot loop of `examples/getting-started/14-ops-on-tensors.mjs` frees its `z`.
- **Numbers that change compile nothing:** the learning rate, the step's count.
- **A model is not needed for any of it.** A model gives layers, losses, `fit()` and files; a Computation gives arithmetic of one's own and its gradients.

### Only in a Computation

- **In a model's layers, losses, metrics and optimizers, and in an op's rules** (`ops.define`), `ops.gradients` throws a `TypeError` that says where gradients are taken. A model's training step differentiates those already. Gradients inside a model's passes would be differentiated again, a second order through training, which is [open question 2](#open-questions).
- **`gw.ops.eager.gradients` is refused by name**, as `input` and `read` are: an eager op is a step of one op, and has nothing to differentiate.
- **No op of one's own can be named "gradients"** (`ops.define`), as none can be named `input` or `split`.

### Declarations

`src/types/ops.d.ts`:

```ts
/** The op builder of a Computation's call(): every op of the builder, and gradients. */
export interface ComputationOps extends OpBuilder {
    gradients(target: SymbolicTensor, sources: SymbolicTensor[]): SymbolicTensor[];
}
```

`ComputationOptions.call` takes `ops: ComputationOps`. `OpBuilder` itself has no `gradients`, so TypeScript refuses it in a layer before the `TypeError` would.

## Steps

1. **`ops.gradients` in a Computation:**
    - The method itself, in `src/ops/eager/gradients.js`: its checks, autodiff's `gradients()`, and zeros for a source that the target does not reach. A Computation's builder is the op builder with it (`step.js`).
    - The `TypeError` in every other builder (`src/core/graph/builder.js`), the name reserved in `ops.define`, and `gw.ops.eager.gradients` refused.
    - The declarations.
    - Its tests, in `tests/unit/ops/computation-gradients.test.js`, on `"js"` and under `npm run test:wasm`:
        - the interpreter's results, bit for bit, -0 and NaN included;
        - central differences in float64 for a network of dense layers with a softmax, a convolution with a max pool, and attention;
        - second derivatives;
        - zeros for a source that the target does not reach, and a target's gradient with respect to itself;
        - the gradients' dtypes (bfloat16's in float32);
        - an update of the weights in the same step, beside a model's training step on the same weights;
        - what it refuses, and where it is refused (a layer, an eager op, `ops.define`).
2. **On the GPUs:** cases in `tests/cases/webgpu/computations.js`, which runs on `"webgpu"`, `"vulkan"` and `"cuda"` in Node, and in the browsers on `"webgpu"`, `"webgl2"` and `"webgl"`:
    - gradients within float32 of the CPU's, their results on the resource;
    - a training loop of one step per run, its weights after it beside the CPU's;
    - a second derivative.
3. **The example, and a step measured:**
    - `examples/getting-started/15-gradients.mjs`: a network learns sin(x) by a loop of one Computation per step (Adam in the step); then its derivative with respect to x, by `ops.gradients`, is compared with cos(x), and its second derivative with -sin(x). It runs in a second on a CPU, so it goes into CI's list.
    - The step of that loop is measured beside the same network's `fit()` step on every backend, in this plan.
4. **The documents** (AGENTS.md, "What to update together"):
    - `docs/architecture/api.md`, and the website's page of ops on tensors (`docs/website/pages/docs/tensor-ops.html`) with its API row;
    - `examples/README.md` and the getting-started README;
    - the eager ops' open question 2, answered;
    - the core plan's Status line.

## What was found (2026-12-29)

- **Step 1** (`src/ops/eager/gradients.js`) needed nothing of autodiff but its export of `gradientDType()`. A Computation's builder is the op builder with `gradients` (`withGradients()`), and every other builder has a `gradients` that throws. Its seven tests (`tests/unit/ops/computation-gradients.test.js`) pass on `"js"` and on `"wasm"`:
    - the interpreter's results, bit for bit, -0 and NaN among them;
    - central differences in float64 within 1e-6, for the products and a softmax, a convolution with a max pool, and attention (the composite op, its CPU kernels in float64);
    - second derivatives: sin's within 1e-15 of -sin, and a Hessian times a vector within 1e-6 of central differences of the gradient;
    - zeros, the target's own 1, and a factor given back as it is;
    - the dtypes: float16's gradient in float16, bfloat16's in float32;
    - a gradient step by a Computation within 1e-6 of a model's SGD step (`fit()`) on the same weights;
    - the refusals.

    `npm test` passed: 1,986 tests, 3 skipped.
- **Step 2:** the two new cases of `tests/cases/webgpu/computations.js` (gradients within float32 of the CPU's, a second derivative among them; 20 steps of a training loop, its losses and weights within 1e-4 of the CPU's) pass on `"webgpu"` in Node, on `"vulkan"` and on `"cuda"` (an RTX 3090), and in Edge on `"webgpu"`, `"webgl2"` and `"webgl"` (its texels of floats and of bytes), on the GPU and on SwiftShader: the browsers' WebGPU and WebGL cases, 1,215 passed and 27 skipped (those that skip by design).
- **Step 3:** `examples/getting-started/15-gradients.mjs` trains its network (64 points of sin(x), 1-32-32-1 with tanh, Adam in the step) to a mean squared error of 1.3e-6 to 4.4e-6 in 2,000 steps. Its derivative at x = 0 is 0.985 to 1.017 against cos(0) = 1. The 2,000 steps took 0.34 s on `"wasm"`, 0.44 on `"js"`, 0.26 to 0.43 on `"cuda"`, 0.37 on `"vulkan"`, and 2.2 on `"webgpu"` in Node.

    The same network beside its `fit()`, one process a backend, timed after a warm-up. A Computation's step is the loss, `ops.gradients` and Adam of the 64 points, 2,000 steps. `fit()`'s epoch is the same 64 points as one batch kept on the resource (`cacheMemory`), with the library's Adam, 500 epochs; it is an epoch's whole cost, so it bounds a step of `fit()` from above:

    | Backend | A Computation's step | `fit()`'s epoch of one batch |
    |---|---|---|
    | `"js"` | 238 µs | 285 µs |
    | `"wasm"` | 202 µs | 224 µs |
    | `"webgpu"` (Node's Dawn) | 965 µs | 1,345 µs |
    | `"vulkan"` | 118 µs | 634 µs |
    | `"cuda"` | 100 µs | 1,027 µs |

    A loop of one's own costs no more than `fit()` on any backend. Both are near 1 ms on Node's `"webgpu"`, so that is the backend's cost of a step there, which `fit()` pays too, not a Computation's; where it goes was not measured here.

## Decisions (proposed)

1. **`ops.gradients` in the builder, not a `gradients` option of the Computation.** The eager ops' open question 2 named `gradients: true`, which would make `run()` resolve to the results and the gradients of a scalar result. In the builder, the gradients are values of the step like any other:
    - a step can use them: update the weights in the same step (one step per iteration, not two), clip them by a norm, or take a second derivative;
    - `run()` keeps one form of result;
    - which values to differentiate, and with respect to what, is said where the values are made.
2. **Only in a Computation.** A model's training step differentiates its layers, losses and optimizers. Gradients taken inside them, such as a gradient penalty or a physics-informed loss, would be differentiated again in training: a feature of its own ([open question 2](#open-questions)).
3. **Zeros where the target does not reach a source**, as JAX gives them, so that a step's results are always tensors. Integer and bool sources are refused. The cost: a weight that the loss does not reach trains not at all, without a word ([risks](#risks)).
4. **A gradient's dtype is autodiff's:** the source's, or for a packed float the native float it widens to, as a model's gradients are kept.
5. **No new op and no change to the compiler.** The gradient ops are emitted into the call's graph by the autodiff that a model's training uses, so every backend runs them as it runs a model's backward pass.
6. **The name "gradients" is reserved** in every op builder: no op of one's own takes it, and outside a Computation it throws, saying where gradients are taken.

## Open questions

1. **A model inside a Computation.** Saliency maps, adversarial examples, style transfer and DeepDream take gradients with respect to the input of a *trained* network: a model built with layers, or imported. A Computation cannot call one. An op such as `ops.apply(model, inputs)` could emit the model's inference pass into the call's graph, its weights read from the model's variables on its resource. Its own plan, if asked for: it involves the model's variable store, precision plans, quantized weights, and models on several resources. **Done (2026-12-30)** in [a model in a Computation](2026-12-30-models-in-computations.md): `ops.predict(model, inputs)` in the call, the models named in the Computation's `models`, on every backend; ResNet-18's and DeiT-tiny's gradients with respect to their images agree with PyTorch's in the zoo, and `examples/image/adversarial/` makes a saliency map and adversarial images with it.
2. **Gradients in a model's layers and losses:** second order through training, for gradient penalties (WGAN-GP, R1) and physics-informed networks. Autodiff would differentiate the gradient ops again. Every built-in op is differentiable, so it may work as it stands, but models, precision plans and sections were never tried with it.
3. **Optimizers outside a model:** the library's optimizers, which keep their state in variables, used in a Computation on tensors (`optimizer.step(ops, weights, gradients, state)`?), so that a loop of one's own needs no Adam written by hand. Answered (2026-12-30) for a model's weights by [a training loop of one's own over a model](2026-12-30-training-loops-over-models.md): in a Computation, `ops.update(model, gradients)` applies the model's own optimizer, its state kept in the model. Over tensors without a model it stays open, as that plan's open question 1.

## Risks

- **Second derivatives through a composite op's gradient** (`attentionGrad`, `lstmGrad`, `maxPoolGrad` and the others) run its decomposition: correct, but larger and slower than its kernel. First derivatives are what the kernels serve.
- **Memory.** A Computation's backward pass keeps the values of its forward pass for its run, as a model's step does. The step's plan reuses memory, and between runs it holds only its scratch memory.
- **Silent zeros.** A source that the target does not reach gets zeros, not an error, as in JAX. PyTorch and TensorFlow.js refuse such a source by default. A check could be added later, an option of `ops.gradients`, if users trip on it.

## Not in this plan

- A tape of eager ops, as PyTorch's autograd and TensorFlow's `GradientTape` keep: `gw.ops.eager` stays without gradients, and a chain to differentiate is a Computation.
- Forward mode (Jacobian-vector products), whole Jacobians and Hessians. Reverse mode taken twice gives Hessian-vector products.
- Variables in a Computation, a batch dimension in a Computation (the eager ops' open question 3), and open questions 1 to 3 above.
