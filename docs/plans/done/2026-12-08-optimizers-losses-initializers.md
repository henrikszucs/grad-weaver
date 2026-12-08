# Plan: Optimizers, losses and initializers

**Status:** done (2026-12-08). The decisions below are confirmed (2026-12-08). All seven steps: the optimizer base, Adam on it with its graph unchanged, weight decay and `clipValue` on every optimizer, AMSGrad, and the learning-rate schedules, saved with their optimizer; SGD, RMSprop and Adagrad, measured on `"js"` and `"wasm"`; Adadelta, Adamax, Nadam and Lion; the regression losses; the classification and segmentation losses; the initializers; the documentation, with a tutorial that compares the choices on one network. Open: the new optimizers' training steps on WebGPU, to be measured on a machine with an adapter (step 2).
**Date:** 2026-12-08
**Related:** the core plan's [Losses and metrics](../2026-11-27-core-architecture.md#losses-and-metrics) and [Variables and state](../2026-11-27-core-architecture.md#variables-and-state), which this extends; [the ops and layers plan](2026-12-07-ops-and-layers.md), whose "Not in this plan" list left optimizers, losses and initializers to a plan of their own; [the integer-weights plan](2026-12-06-integer-weights.md), whose master weights and scaled weights every optimizer updates as Adam does.

## Goal

Train the models people port from Keras and PyTorch with the optimizers, learning rates, losses and starting weights they were trained with:

- SGD with momentum, RMSprop and Adagrad, then the other Keras optimizers that cost little once those exist: Adadelta, Adamax, Nadam and Lion, and AMSGrad as an option of Adam;
- weight decay on every optimizer, not only AdamW, and clipping gradients by value;
- learning-rate schedules that a saved model keeps;
- Keras's losses for regression, classification and segmentation, and label smoothing;
- Keras's initializers.

Each follows the rules every part follows: optimizers and losses are written in ops, so they run on every backend, and the compiled steps agree with the interpreter bit for bit on the CPU, within float32 precision on a GPU; initializers run on the host from a seed, so a model's starting weights do not depend on its device; everything is saved and loaded.

## What exists

- **Optimizers** (`src/optimizers/`): the base class `Optimizer` has `learningRate` (a number, or a function of the step number, evaluated on the host each step and fed in as a float64 scalar) and `clipNorm` (all gradients scaled together when their global norm exceeds it, Keras's `global_clipnorm`); `apply(graph, ops, updates, learningRate)` emits an `assign` for every variable. `Adam` (beta1 0.9, beta2 0.999, epsilon 1e-7: Keras's defaults) keeps its step count and its averages in variables of the graph (`optimizer/step`, `optimizer/<variable>/m` and `/v`), in float32 at least, computes its bias corrections as float64 scalars (exp(t · log β)), and updates the float32 master of a narrow weight. `AdamW` is Adam with decoupled weight decay (`decayed()`, default 0.004), with the same variables. A model file records a built-in optimizer as its type name and options (`settings.js`), or null for a class of one's own or a learning rate given as a function; a checkpoint saves its state.
- **Losses** (`src/losses/`): `Loss` gives one value per sample (`call(yTrue, yPred, ops)`, shape [batch]) and says what targets it takes (`targetOf()`); the model averages over samples and weighs the losses (`lossWeights`). Built in: `MeanSquaredError`, `SoftmaxCrossEntropy`, `SparseSoftmaxCrossEntropy` (`ignoreClass`) and `BinaryCrossEntropy`. The cross-entropies take scores, not probabilities, so that they are calculated without overflow; integer outputs and targets are calculated in float32. A loss is part of the graph, so a new one needs nothing new in a model file.
- **Initializers** (`src/initializers/`): values in doubles on the host, from a Philox stream per variable: `Zeros`, `Ones`, `RandomUniform`, `HeNormal` (a normal distribution, not truncated, with deviation √(2 / fanIn)), `GlorotUniform` and `Orthogonal`. Dense and the convolutions start `HeNormal` (Keras's Dense starts GlorotUniform). A model file holds weights, not initializers.

## What is missing

Compared with Keras 3 (its source, read for this plan) and PyTorch's `torch.optim` and `torch.nn`:

| Family | Missing |
| --- | --- |
| Optimizers | SGD (momentum, Nesterov), RMSprop (momentum, centered), Adagrad, Adadelta, Adamax, Nadam, Lion; Adam's `amsgrad`; weight decay on every optimizer, and which variables it skips; clipping each value of a gradient |
| Learning rates | ExponentialDecay, PiecewiseConstantDecay, PolynomialDecay, InverseTimeDecay, CosineDecay (with warmup), CosineDecayRestarts. A saved model keeps none today: a function is not data |
| Losses | MeanAbsoluteError, Huber, LogCosh, MeanSquaredLogarithmicError, MeanAbsolutePercentageError, CosineSimilarity, Poisson, KLDivergence; label smoothing on the cross-entropies; focal cross-entropies (binary, softmax, sparse); Hinge, SquaredHinge, CategoricalHinge; Dice and Tversky |
| Initializers | Constant, RandomNormal, TruncatedNormal, VarianceScaling, GlorotNormal, HeUniform, LecunNormal, LecunUniform, Identity |

**Not in this plan.** Each is for a plan of its own, or an open question below:

- metrics (precision, recall, AUC, top-k accuracy, which needs a `topK` op);
- the CTC loss, which needs a scan of log-sum-exp over time (an op of its own); Keras's Circle and generalized cross-entropy, which few models use;
- weights per sample or per class ([open question 10](../2026-11-27-core-architecture.md#open-questions) of the core plan);
- Lamb, Adafactor, Ftrl, Muon and L-BFGS; a moving average of the weights; gradients accumulated over several batches; loss scaling for float16 training;
- callbacks that change the learning rate as training goes (ReduceLROnPlateau).

## Design

### Optimizers

**One shape for every update.** Adam already does what each optimizer needs: state in variables named `optimizer/<variable>/<slot>`, in float32 at least (in float16 squared gradients underflow); the gradient cast to that dtype; coefficients that change with the step computed as float64 scalars and cast once; the weight read with `ops.read()` (the master of a narrow weight), updated in the state's dtype and assigned back in its own. These parts move into the base class, so that each optimizer writes only its rule: the slots it keeps, and the new weight from the gradient, the weight and the slots. Adam is rewritten on them and emits the same graph it does today; a test compares the two graphs, and a checkpoint keeps its variable names.

**The rules** are Keras 3's, defaults included ([decision 1](#decisions)). g is a gradient, η the step's learning rate, w the weight, t the number of updates so far, this one included:

| Optimizer | Options (defaults) | State per variable | Update |
| --- | --- | --- | --- |
| `SGD` | learningRate 0.01, momentum 0, nesterov false | m, if momentum > 0 | m ← μm − ηg, then w ← w + m, or with Nesterov w ← w + μm − ηg; without momentum w ← w − ηg |
| `RMSprop` | learningRate 0.001, rho 0.9, momentum 0, epsilon 1e-7, centered false | v; a, if centered; m, if momentum > 0 | v ← ρv + (1 − ρ)g²; d = v + ε, or centered (a ← ρa + (1 − ρ)g) d = v − a² + ε; Δ = ηg / √d; w ← w − Δ, or with momentum m ← μm + Δ, w ← w − m |
| `Adagrad` | learningRate 0.001, initialAccumulatorValue 0.1, epsilon 1e-7 | a, starting at initialAccumulatorValue | a ← a + g²; w ← w − ηg / √(a + ε) |
| `Adadelta` | learningRate 0.001, rho 0.95, epsilon 1e-7 | a, d | a ← ρa + (1 − ρ)g²; Δ = −√(d + ε) g / √(a + ε); d ← ρd + (1 − ρ)Δ²; w ← w + ηΔ |
| `Adamax` | learningRate 0.001, beta1 0.9, beta2 0.999, epsilon 1e-7 | m, u, and the step | m ← m + (1 − β₁)(g − m); u ← max(β₂u, \|g\|); w ← w − ηm / ((1 − β₁ᵗ)(u + ε)) |
| `Nadam` | learningRate 0.001, beta1 0.9, beta2 0.999, epsilon 1e-7 | m, v, and the step and a product of momenta (two scalars) | μₜ = β₁(1 − 0.5 · 0.96ᵗ); P ← P · μₜ; m and v as Adam's; m̂ = μₜ₊₁m / (1 − Pμₜ₊₁) + (1 − μₜ)g / (1 − P); v̂ = v / (1 − β₂ᵗ); w ← w − ηm̂ / (√v̂ + ε) |
| `Lion` | learningRate 0.001, beta1 0.9, beta2 0.99 | m | w ← w − η sign(β₁m + (1 − β₁)g); m ← β₂m + (1 − β₂)g |
| `Adam` | adds amsgrad false | adds v̂, if amsgrad | v̂ ← max(v̂, v), which takes v's place in the update |

The scalars (β₁ᵗ, μₜ, the product P) are float64 values of the graph, as Adam's corrections are: Nadam's product is a float64 variable of one element, which on a GPU the host keeps and updates, as it calculates the other float64 scalars. Every rule is element-wise, so each variable's update fuses into one loop or shader. Lion needs `sign`, Adamax `maximum` and `abs`: every op the rules use exists.

**Weight decay belongs to every optimizer** ([decision 2](#decisions)), as Keras's `weight_decay`: the option `weightDecay` (default 0), decoupled from the gradient: each step first takes w ← w − η · weightDecay · w, then the optimizer's update. This is AdamW's `decayed()`, moved into the base class; AdamW stays as the name of Adam with a default of 0.004, so its files and checkpoints do not change. `excludeFromWeightDecay` lists strings, and a variable whose name holds one of them is not decayed, as in Keras (`["bias", "gamma", "beta"]`, say, for biases and normalization). Without decay nothing is emitted, so Adam's graph is unchanged.

**`clipValue`** clips each value of each gradient to [−clipValue, clipValue], with `clip`, before `clipNorm` if both are given. Keras allows one kind of clipping at a time; both at once is what PyTorch users do with `clip_grad_value_` and `clip_grad_norm_`.

**Learning-rate schedules** (`gw.optimizers.schedules`) are objects, so that a model file keeps them ([decision 3](#decisions)): Keras's `ExponentialDecay`, `PiecewiseConstantDecay`, `PolynomialDecay`, `InverseTimeDecay`, `CosineDecay` (with `warmupTarget` and `warmupSteps`) and `CosineDecayRestarts`, with Keras's options in camelCase (`initialLearningRate`, `decaySteps`, ...). A schedule extends `LearningRateSchedule`, whose `rateAt(step)` gives the rate of a step (0 for the first, as Keras's `iterations`), in doubles on the host; `learningRate` takes a number, a function or a schedule. A built-in schedule is saved inside its optimizer's settings, `{ "type": "sgd", "learningRate": { "type": "cosineDecay", ... }, ... }`; a schedule of one's own, like a function, makes the optimizer's settings null, as a class of one's own does today. A checkpoint already holds the step count (`training.step`), so a resumed run continues the schedule where it stopped.

**Saving:** each built-in optimizer has a `typeName` ("sgd", "rmsprop", "adagrad", "adadelta", "adamax", "nadam", "lion") in `settings.js`'s registry, and its state is in variables, so checkpoints need nothing new. No `MODEL_FORMAT` raise: files written without a schedule are what they are today, and an older GradWeaver that meets a schedule refuses its settings with the error it gives for any learning rate that is not a number.

**Where the rules differ from PyTorch's.** Porting hyperparameters from PyTorch changes some numbers, which the website's optimizer page lists: PyTorch's SGD keeps its momentum without the learning rate (b ← μb + g, w ← w − ηb), the same updates only while η is constant; its RMSprop defaults to α = 0.99 and adds ε outside the square root; its epsilons are 1e-8. GradWeaver's Adam follows the published algorithm, as PyTorch's does: Keras's adds ε before the bias correction (w ← w − η√(1 − β₂ᵗ)/(1 − β₁ᵗ) · m / (√v + ε)), which amounts to an ε larger by 1 / √(1 − β₂ᵗ), about 32 times in the first step and nearly 1 after a few thousand. Adam keeps its form, since changing it would change every model trained so far.

### Losses

Each loss is written in ops, as the existing ones are: one value per sample, the mean over its positions where a sample has several, calculated in floats.

| Loss | Options | Per position |
| --- | --- | --- |
| `MeanAbsoluteError` | | \|ŷ − y\| |
| `Huber` | delta 1 | ½x² where \|x\| ≤ δ, δ(\|x\| − ½δ) beyond, for x = ŷ − y |
| `LogCosh` | | log cosh x, as x + softplus(−2x) − log 2, which cannot overflow |
| `MeanSquaredLogarithmicError` | | (log1p(max(ŷ, ε)) − log1p(max(y, ε)))², ε = 1e-7 |
| `MeanAbsolutePercentageError` | | 100 \|y − ŷ\| / max(\|y\|, ε) |
| `CosineSimilarity` | axis −1 | −(ŷ / ‖ŷ‖) · (y / ‖y‖) along the axis, each norm at least 1e-7, as Keras 3's `normalize()` |
| `Poisson` | | exp(s) − y·s, of log rates s ([decision 4](#decisions)) |
| `KLDivergence` | | Σ y (log y − logSoftmax(s)) over the classes, of scores s and target probabilities y; a term with y = 0 is 0 |
| `BinaryFocalCrossEntropy` | gamma 2, alpha 0.25, applyClassBalancing false, labelSmoothing 0 | the binary cross-entropy of scores, times (1 − pₜ)^γ, and α or 1 − α with class balancing |
| `SoftmaxFocalCrossEntropy`, `SparseSoftmaxFocalCrossEntropy` | gamma 2, alpha 0.25; labelSmoothing, or ignoreClass | −α (1 − p)^γ log p of the true class, from log-softmax |
| `Hinge`, `SquaredHinge` | | max(1 − yŷ, 0), squared or not; targets of 0 and 1 become −1 and 1, as in Keras |
| `CategoricalHinge` | | max(0, max of (1 − y)ŷ − Σ yŷ + 1) |
| `Dice` | | 1 − 2Σ yŷ / (Σ y + Σ ŷ + ε) over a sample's positions |
| `Tversky` | alpha 0.5, beta 0.5 | 1 − TP / (TP + α FP + β FN + ε), TP = Σ yŷ, FP = Σ (1 − y)ŷ, FN = Σ y(1 − ŷ) |

- **`labelSmoothing`** (default 0) on `SoftmaxCrossEntropy`, `SparseSoftmaxCrossEntropy` and `BinaryCrossEntropy`, as Keras's: the targets become y(1 − α) + α / classes, or y(1 − α) + α/2 for yes-or-no. The sparse loss smooths its one-hot targets without making them: the loss is (1 − α) times the named class's term plus α times the mean of every class's.
- **What each takes** ([decision 4](#decisions)): scores where the loss takes the log or the exp of a probability or a rate (the cross-entropies, focal, KL divergence, Poisson), so that it cannot overflow or take the log of 0; values as Keras takes them otherwise (Dice and Tversky take probabilities, the hinges any values).
- **One value per sample** ([decision 5](#decisions)): Dice and Tversky over each sample's positions, where Keras's default (`axis=None`) takes the whole batch at once. A loss here averages over samples, so that an epoch's loss and a batch split among resources are exact.
- Every loss is element-wise work and reductions over a sample, so it runs on every backend as it is, with the ops that exist (`log1p`, `softplus`, `logSoftmax`, `select`, `maximum`).

### Initializers

- **`VarianceScaling`** (`scale` 1, `mode` "fanIn", "fanOut" or "fanAvg", `distribution` "truncatedNormal", "untruncatedNormal" or "uniform") is Keras's: a deviation of √(scale / n), divided by 0.87962566103423978 for the truncated normal (the deviation of a standard normal cut at ±2), or a uniform limit of √(3 · scale / n). The fans are Keras's, as `GlorotUniform` computes them now: for a kernel of more than two dimensions, its last two times the product of the others.
- **The named ones are its presets:** `GlorotNormal` (1, fanAvg, truncated), `HeUniform` (2, fanIn, uniform), `LecunNormal` (1, fanIn, truncated), `LecunUniform` (1, fanIn, uniform), and `GlorotUniform` (1, fanAvg, uniform), whose values do not change. `HeNormal` stays a normal distribution that is not truncated ([decision 6](#decisions)).
- **`RandomNormal`** and **`TruncatedNormal`** (`mean` 0, `stddev` 0.05, as Keras's); the truncated one draws again for a value more than two deviations from the mean, so how many numbers a variable takes from its stream depends on the draws, which stay repeatable from the seed. **`Constant`** (`value`); **`Identity`** (`gain` 1), for matrices, with ones on the diagonal of a matrix that is not square, as Keras's.
- All stay on the host, in doubles, from the variable's stream; a model file holds none of them.

## Steps

Each step lands with its declarations (`src/types/`), `docs/architecture/api.md`, the website's pages (`optimizers.html`, `losses.html`, and a new `initializers.html`, with `DOCS` and `PRECACHE`), and its tests.

1. **The optimizer base:** the update's shared parts, with Adam on them and its graph unchanged; `weightDecay` and `excludeFromWeightDecay` on every optimizer, AdamW as Adam's default; `clipValue`; Adam's `amsgrad`; the learning-rate schedules, saved with their optimizer. Done (2026-12-08): the base class (`src/optimizers/optimizer.js`) has `updateCount()`, `updateEach()` around a rule (which declares its state with `slot(name)` and returns the new weight from the decayed one) and `decayed()`, declared as protected, so that an optimizer of one's own writes only its rule too. Adam's and AdamW's update graphs hash as they did before (`tests/optimizer-rules.test.js` pins them), so compiled steps and checkpoints are unchanged. AdamW is Adam with `static defaultWeightDecay = 0.004`, saved with its `weightDecay` always, as before. The schedules (`src/optimizers/schedules/`) agree with Keras's at 60 steps each, and Adam with AMSGrad, weight decay and its exclusions, `clipValue` and a schedule agrees with Keras's through `apply_gradients()` within float32 precision (`tests/keras-optimizers.test.js`); the rules run in the interpreter and compiled agree bit for bit (`tests/optimizer-steps.js`, for the next steps' rules too). A checkpoint with a schedule resumes bit for bit. Where the build departs from Keras:
    - **`CosineDecayRestarts` counts restarts as they are, at a period's start.** Keras's count, the floor of a logarithm, rounds to the period before at some starts that fall on a step (step 211 with periods of 16 and a `tMul` of 1.5; step 331 with 100 and 1.1), where its rate is that period's end, about `alpha`; the count is corrected against the period's start, which a step reaches up to 1e-10 of it. Its `mMul` lowers the cosine and not the floor of `alpha`, as Keras's does.
    - **`tMul` is at least 1**: shorter periods add up to a finite number of steps, after which Keras's rate is NaN.
2. **SGD, RMSprop and Adagrad.** Measure a training step of each benchmark model with each beside Adam (a new `tests/bench/optimizers.mjs`), on `"js"`, `"wasm"` and WebGPU: the update is element-wise and fused, so it should cost what Adam's does or less. Done (2026-12-08): `SGD`, `RMSprop` and `Adagrad` (`src/optimizers/sgd.js`, `rmsprop.js`, `adagrad.js`) are each a rule on the base, with Keras 3's options and defaults, and a slot only where an option asks for one (SGD's velocity with momentum; RMSprop's mean gradient when `centered`, its velocity with momentum). The base gained `static defaultLearningRate` (0.001; SGD's 0.01), beside `defaultWeightDecay`, and `slot(name, start)`, which starts a slot at a value through an initializer of the variable, not an array (Adagrad's sum at `initialAccumulatorValue`). Each rule agrees with a loop in float64 over steps with zeros and a NaN (`tests/optimizer-loops.test.js`), with Keras's own within 2e-6 (`tests/keras-optimizers.test.js`: SGD plain, with momentum and with Nesterov, RMSprop plain and centered with momentum, Adagrad), and compiled with the interpreter bit for bit; a checkpoint of each resumes bit for bit with its slots (`tests/model-file.test.js`); each trains on WebGPU (SwiftShader) and on WebGL 2 and 1 as on the CPU, its update on the GPU. Each update fuses into one loop per variable: SGD's with momentum of 4 ops, Adagrad's 7, RMSprop's 9, Adam's 14.

    A training step, against the benchmark's own optimizer (AdamW for `shakespeare`, Adam otherwise), from `tests/bench/optimizers.mjs --threads 8 --runs 3` in WSL (50 timed steps, the median of 3 runs; SGD with momentum 0.9 at a learning rate of 0.01, RMSprop at 0.001, Adagrad at 0.01):

    | Benchmark | `"js"`: own, ms | SGD | RMSprop | Adagrad | `"wasm"`: own, ms | SGD | RMSprop | Adagrad |
    | --- | --- | --- | --- | --- | --- | --- | --- | --- |
    | `mnist` | 4.03 | 0.83× | 0.82× | 0.87× | 2.00 | 0.87× | 0.99× | 0.90× |
    | `mnist-cnn` | 132.1 | 0.99× | 0.98× | 0.99× | 45.6 | 1.01× | 1.01× | 1.04× |
    | `fashion-mnist` | 4.63 | 0.63× | 0.74× | 0.71× | 2.28 | 0.80× | 0.91× | 0.83× |
    | `cifar10` | 53.9 | 0.70× | 0.83× | 0.84× | 21.3 | 0.84× | 0.87× | 0.87× |
    | `cifar10-cnn` | 226.6 | 0.98× | 0.98× | 0.98× | 86.5 | 1.02× | 1.03× | 1.04× |
    | `cifar100` | 56.2 | 0.71× | 0.84× | 0.82× | 22.2 | 0.82× | 0.87× | 0.85× |
    | `california-housing` | 0.77 | 0.89× | 0.88× | 0.85× | 0.48 | 0.77× | 0.80× | 0.77× |
    | `shakespeare` | 144.7 | 0.99× | 1.00× | 1.00× | 79.3 | 0.99× | 1.00× | 1.00× |

    Where the variables are a large part of the work (the Dense networks), the three cost less than Adam; in the convolutional networks and the Transformer, the step is the layers' work, and they cost what Adam's does, within the 4% that a ratio moves by from run to run (a step's own time moves more: `mnist-cnn` took 122.7 ms on `"js"` in one run and 132.1 in the next, with none of its loops threaded otherwise). Every optimizer trains every model, to the same result on both backends.

    **What the measurement changed: the work of a generated loop.** At first, on `"wasm"`, RMSprop's `mnist` step took 1.11 to 1.17 times Adam's, and Adagrad's 1.10. A fused loop runs on the device's threads when its work reaches `THREAD_WORK` (2^20 multiply-adds, `threads/run.js`), and a generated loop counted 1 per op and element: Adam's update of the 784 x 128 kernel (14 ops, 1.4 million) was shared, RMSprop's (9 ops, 903,000) and Adagrad's (7) ran on one thread. (On `"js"` no update is shared: its variables are not on shared memory.) An op of a generated loop now counts 4 (`OP_WORK` in `src/backend/js/emit.js`), as an element of a reduction does: RMSprop's `mnist` step on `"wasm"` went from 2.37 ms to 1.98, Adagrad's from 2.12 to 1.79. Three rounds of both, interleaved, made `shakespeare`'s step 6.5% shorter with any optimizer, on `"js"` too (156.5 ms to 144.7; its single-op loops of 64 x 64 x 64 elements are now shared), and `fashion-mnist`'s with RMSprop 21%; the others moved by 2% or less, `mnist-cnn` 2% up in each round, though none of its loops changes threading (its runs with the change went second).

    Open: the steps on WebGPU, which this machine (WSL) has no adapter for; to be measured on Windows with `optimizers.mjs --backend webgpu`.
3. **Adadelta, Adamax, Nadam and Lion.** Done (2026-12-08): each a rule on the base (`src/optimizers/adadelta.js`, `adamax.js`, `nadam.js`, `lion.js`), with Keras 3's rules, options and defaults. Adamax and Nadam count updates in `optimizer/step`, as Adam does; Nadam keeps the product of its momenta in a float64 variable of one value, `optimizer/momentumProduct`, starting at 1 (the base's `Filled` initializer, now exported), and calculates from it the coefficients of m and g in m̂ as float64 scalars, cast once, μ(t+1) / (1 − Pμ(t+1)) and (1 − μt) / (1 − P), where Keras multiplies and divides each element by them in float32. Each rule agrees with a loop in float64 (Nadam's product too) and with Keras's own within 2e-6 (each with its defaults and with other options, weight decay and `clipValue` among them), and compiled with the interpreter bit for bit; a checkpoint of each resumes bit for bit with its state, the count of updates and Nadam's product included; each trains on WebGPU (SwiftShader) and on WebGL 2 and 1 as on the CPU, every weight's update on the GPU and on the host only the step's scalars (Nadam's in one fused group of float64 coefficients). Where the build departs from Keras:
    - **Lion's `beta1` and `beta2` are from 0 to 1.** Keras refuses a `beta1` of 0, with which Lion is signSGD (a rule still, which Keras calls degenerate), and takes any `beta2`, though above 1 the momentum grows without bound.
4. **The regression losses:** MeanAbsoluteError, Huber, LogCosh, MeanSquaredLogarithmicError, MeanAbsolutePercentageError, CosineSimilarity and Poisson. Done (2026-12-08): in `src/losses/regression.js` beside `MeanSquaredError`, the losses module split by family (`loss.js`, the base and what the built-in losses share; `cross-entropy.js`, the cross-entropies moved unchanged; `index.js`, the surface), with Keras 3's formulas: Huber's δ|x| − ½δ² beyond δ, LogCosh as x + softplus(−2x) − log 2, CosineSimilarity normalizing as Keras 3's `normalize()` does (each norm at least 1e-7, where Keras 2's `l2_normalize` had √1e-12), Poisson of log rates. Each agrees per sample with a loop in float64 (`tests/losses-regression.test.js`: within 1e-12 in float64 and 1e-6 in float32, compiled bit for bit with the interpreter), with Keras's own within 1e-5 in float32 (`tests/keras-losses.test.js`, which gives Keras Poisson's rates, exp(s)), and with a numerical gradient (`tests/autodiff.test.js`); differences of 2e4 give finite losses; integer and bool outputs and targets are calculated in float32; a model trains with each, and saved and loaded gives the same losses; each trains on WebGPU (SwiftShader) and on WebGL 2 and 1 as on the CPU, its work on the GPU, the host adding up the samples' losses in float64 as for every loss. The GPU case of the optimizers now also counts what a step submits: one wait per step with each optimizer, Nadam's product of momenta on the host included, which the Risks asked for. Where the build departs from Keras:
    - **`MeanSquaredLogarithmicError` takes log1p(max(x, ε))**, where Keras takes log(max(x, ε) + 1): more exact near 0.
    - **`Poisson` takes log rates** ([decision 4](#decisions)).
5. **The classification and segmentation losses:** label smoothing, KLDivergence, the focal cross-entropies, the hinges, Dice and Tversky. Done (2026-12-08): `labelSmoothing` on the three cross-entropies, which at 0 emits no op (each graph hashes as before); `KLDivergence` beside them in `cross-entropy.js`; the focal losses in `src/losses/focal.js`, the hinges in `hinge.js`, Dice and Tversky in `segmentation.js` (Keras's epsilon now in `loss.js`, and the check of an axis of classes in `classes.js`). The sparse cross-entropy smooths without making one-hot targets, as Keras 3's does: 1 − α of the named class's term and α of the mean of every class's. The focal losses take 1 − p as −expm1(log p) of log-softmax, and 1 − pt as y·sigmoid(−s) + (1 − y)·sigmoid(s), exact where the model is sure; for 0 < γ < 1, whose power has an infinite slope at 0, the power is taken of 1 where its base is 0 and set to 0, so that a sure answer's gradient is 0 and not 0 · ∞ = NaN (tested at scores of 800). Each agrees per sample with a loop in float64 (`tests/losses-classification.test.js`: within 1e-12 in float64 and 1e-6 in float32, compiled bit for bit with the interpreter), and with Keras's own within 1e-5 in float32 (`tests/keras-losses.test.js`, now converting what Keras takes in another form: the scores of KL divergence to probabilities, the class numbers of the sparse focal loss to one-hot rows for Keras's categorical one, and giving Dice and Tversky a sample's axes; every case within 1.2e-7 but KL divergence, 3e-6 apart where Keras counts a target of 0 as 1e-7), and with a numerical gradient (`tests/autodiff.test.js`). Where one loss is another, bit for bit: the focal losses with γ = 0 (and α = 1 for the softmax one) and the cross-entropies, the sparse focal loss and the softmax one of one-hot targets. Scores of ±1e4 give finite losses; integer and bool outputs and targets are calculated in float32; a model trains with each, and saved and loaded gives the same losses; each trains on WebGPU (SwiftShader) and on WebGL 2 and 1 as on the CPU, its work on the GPU, but on WebGL 1 the comparisons of the sparse losses' class numbers, int32, which it leaves to the host, as before. Where the build departs from Keras:
    - **KLDivergence takes scores** ([decision 4](#decisions)), and a term of a target of 0 is 0, where Keras clips targets and probabilities to [1e-7, 1].
    - **The focal losses take scores** ([decision 4](#decisions)), as Keras's with `from_logits`; the softmax one calculates p exactly from log-softmax, where Keras's clips it to [1e-7, 1 − 1e-7]. Keras has no sparse focal loss: `SparseSoftmaxFocalCrossEntropy` is its categorical one of one-hot targets.
    - **Hinge and SquaredHinge take a target of 0 as −1, each on its own**, where Keras converts 0 and 1 to −1 and 1 only when every target of the batch is one or the other: the same for targets of 0 and 1 or of −1 and 1, and a sample's loss never depends on the others of its batch.
    - **Dice and Tversky are over each sample's positions** ([decision 5](#decisions)), as Keras's with the axes of a sample; its default (`axis=None`) takes the whole batch at once.
6. **The initializers.** Done (2026-12-08): `src/initializers/` split by kind (`initializer.js`: the base, `Zeros`, `Ones`, `Constant`; `distributions.js`: `RandomUniform`, `RandomNormal`, `TruncatedNormal`; `scaling.js`: `VarianceScaling` and its presets; `matrices.js`: `Orthogonal`, `Identity`). The presets extend a base that `VarianceScaling` extends too, so that they take only `seed`. `HeNormal` and `GlorotUniform` became presets with their values unchanged bit for bit, and so did the moved ones (hashes pinned in `tests/initializers.test.js`). `tests/keras-initializers.test.js` compares the fans with Keras's `compute_fans` exactly, the spread of every random initializer with Keras's draws, and `Constant` and `Identity` value for value. The website's documentation has a page of its own, `initializers.html`.
7. **Document:** the core plan's "Losses and metrics" and its status line; `docs/architecture/model.md` (the optimizer's shared update) and `api.md`; the README; the examples where one would train better with what lands (an example may use SGD with momentum and a cosine schedule); this plan marked done and moved to `done/`. Done (2026-12-08): the core plan's "Losses and metrics" lists what landed, and its status line names this plan; `docs/architecture/model.md` describes the optimizer's update (the base class, `updateEach()` and its slots, the clipping and the learning rate the build gives it), and `api.md` had each namespace's members from its step. The README has a line of features for training. A tutorial, `examples/getting-started/10-training-options.mjs`, trains one network (two Dense layers of 32, three spiral arms, 40 epochs) with each choice from the same starting weights and the batches in one order, and prints the loss and accuracy on test points; it runs in CI (2 seconds). What it measured, and its comments say:
    - **SGD with momentum wants a smaller learning rate, or a schedule.** Plain SGD at 0.1 reached 77.3%; with momentum 0.9 at 0.1, 78.0%, its steps about ten times larger; at 0.03, 96.7%; at 0.1 lowered by `CosineDecay` (with Nesterov), 100%, as Adam at 0.01. AdamW with label smoothing 0.1 reached 99.0%, Lion at 0.002 95.0%.
    - **The starting weights of a tanh network:** GlorotNormal 40.3%, LecunNormal 83.0%, HeNormal (Dense's default) 94.0%. Glorot divides by the average of the fans, 17 for the first layer's 2 inputs and 32 outputs, which starts it at a deviation of 0.24, where tanh is nearly linear. The first draft of the tutorial said GlorotNormal suited tanh best; the measurement said otherwise, and the comments say what it showed.

    The website has a post of release notes for this step and the last (`pages/news/initializers.html`), and the optimizers page links the tutorial.

## Testing

- **Optimizers:** each rule against a loop in float64 written in the test, over several steps of given gradients, among them zeros and NaN; a narrow variable updates its float32 master; Adam's graph is the same as before step 1. Against Keras's own optimizers (`tests/keras-optimizers.test.js`): the same starting weights and the same gradients, step after step through `apply_gradients`, agree within float32 precision (Adam within the difference its ε makes, which the test bounds), skipped where no Python has Keras, as the other Keras tests are. Compiled steps agree with the interpreter bit for bit on `"js"` and `"wasm"`, the GPU cases within float32 precision (`tests/webgpu-cases/training.js` and the WebGL cases). A checkpoint saved halfway and resumed trains bit for bit as one run, for each optimizer and with a schedule. The settings of each optimizer and schedule survive a model file. Options out of range are refused with a TypeError that names them.
- **Schedules:** each schedule's rates at chosen steps against Keras's own, and against the formula in doubles.
- **Losses:** values against loops in float64 in the test and against Keras's own (`tests/keras-losses.test.js`, with `from_logits=True` where Keras has it, and probabilities made with softmax where it does not); a numerical gradient check each (`tests/autodiff.test.js`); scores of ±1e4 give finite losses where the formula allows; integer and bool outputs and targets; each trains a small model on every backend.
- **Initializers:** the mean and variance over a large shape within what the distribution allows, nothing beyond two deviations for the truncated ones, the fans of each kind of kernel against Keras's `compute_fans`, the same values from the same seed, and the values of the existing initializers pinned, so that no model's starting weights change.

## Risks

- **Libraries disagree.** Keras and PyTorch write SGD's momentum, RMSprop's ε and Adam's ε differently, and their defaults differ; a model ported with its hyperparameters trains a little differently. The plan follows Keras, as the layers do, and the documentation names each difference.
- **Narrow dtypes.** Adagrad's sum of squares only grows, and Adadelta keeps squares of updates, which underflow in float16: the state stays in float32 at least, as Adam's does.
- **float64 scalars on a GPU.** Nadam's product of momenta is a float64 variable, which a GPU cannot hold: the host keeps it, as it computes Adam's corrections now. A test checks that it adds no wait to a step on a GPU (counting submits, as the training cases do).
- **Older readers.** A file whose optimizer has a schedule cannot be loaded with its optimizer by a GradWeaver from before step 1. That is the usual direction of compatibility.
- **Fewer examples than features.** Most of these change how well a model trains, not whether it runs; the tests check the numbers, and the examples show only a few.

## Decisions

Confirmed on 2026-12-08:

1. **Keras 3's update rules and defaults** for the new optimizers, as its source writes them; Adam keeps the published form it has (PyTorch's too), which differs from Keras's only in how ε is scaled in the first steps.
2. **Weight decay is decoupled and belongs to every optimizer**, as Keras's `weight_decay`; AdamW stays as Adam with a default of 0.004, with the same variables and files.
3. **Learning-rate schedules are objects that a model file saves** inside the optimizer's settings, without a new file format; a function stays allowed, and is not saved.
4. **Losses take scores wherever they take the log or exp of a probability or a rate**: the focal cross-entropies and KL divergence take scores, Poisson takes log rates (as PyTorch's `PoissonNLLLoss` by default). Dice, Tversky and the hinges take what Keras's take.
5. **One value per sample**, for every loss: Dice and Tversky over a sample's positions, not over the whole batch as Keras's default.
6. **HeNormal keeps its normal distribution, not truncated.** Dense and the convolutions start with it, so truncating it, as Keras does, would change the starting weights of every model and the numbers every example and benchmark reports. The new normal presets (GlorotNormal, LecunNormal) truncate, as Keras's, and `VarianceScaling` gives either. Truncating HeNormal too, and accepting the change once, was weighed and not taken.
7. **Names in GradWeaver's form:** "CrossEntropy" as in the existing losses, and "Softmax" for the losses of scores that Keras calls "Categorical": `SoftmaxFocalCrossEntropy`, `SparseSoftmaxFocalCrossEntropy`, `BinaryFocalCrossEntropy`; options in camelCase (`initialAccumulatorValue`, `labelSmoothing`, `warmupSteps`).

## Open questions

1. **Gradients accumulated over several batches** (Keras's `gradient_accumulation_steps`): a large batch on a small device. The step would add its gradients to variables and update every n-th time, which needs either two kinds of training step or a `select` on a counter around every update.
2. **A moving average of the weights** (Keras's `use_ema`), which `evaluate()` and `predict()` would use: a second copy of every weight.
3. **Loss scaling** for training in float16, which master weights make less needed: is it needed with precision plans?
4. **Callbacks that change the learning rate** (ReduceLROnPlateau) and early stopping: built-in callbacks, or a recipe with `callbacks.onEpochEnd`? Whether changing `optimizer.learningRate` during `fit()` takes effect at the next step needs checking first.
5. **More optimizers:** Lamb and Adafactor (large models; Adafactor keeps less state), Muon, Ftrl.
6. **The CTC loss**, for speech and handwriting: a scan of log-sum-exp over time, an op of its own.
