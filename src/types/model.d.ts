// The `model` namespace: the options of creating, loading, training, evaluating and saving a
// model and the logs they give back; what the compiler reports (`plan()`, `diagnostics()`); and
// the `Model` class, with `create` and `import`. It stays one block in one file, as every
// namespace does (see src/index.d.ts), hence its length.

/// <reference lib="esnext.disposable" />

import { data } from "./data.js";
import { layers } from "./layers.js";
import { losses } from "./losses.js";
import { metrics } from "./metrics.js";
import { optimizers } from "./optimizers.js";
import { ChunkCallback, DType, DTypeLike, ModelSource, Shape } from "./shared.js";

export namespace model {
    /**
     * An option that the options objects of this namespace do not have (a misspelt one, say) is
     * refused with a TypeError that lists theirs: those of `create`, `import` and their `compile`,
     * of `fit`, its `callbacks`, `earlyStopping` and `reduceOnPlateau`, `evaluate`, `predict`, `export`, `importWeights`, `getWeights`
     * and `setWeights`.
     */
    export interface CompileOptions {
        /** Force a kernel for an op, by kernel name. For debugging. */
        kernels?: Record<string, string>;
        /** `false` turns element-wise fusion off. Results are the same; for debugging. Default: true. */
        fusion?: boolean;
        /**
         * `false` turns the rewrite rules off: patterns that a backend runs as one op, such as a
         * Dense or Conv2D layer's product, bias and activation. Results are the same (bit for bit
         * on "js"); for debugging and comparison. Default: true.
         */
        rewrites?: boolean;
        /**
         * `false` turns off the work kept between a step's runs: work on the weights alone (a
         * batch normalization's square root of its variance, a weight cast to bfloat16 by
         * `precision`, the weights of a layer that does not train while the others do) is done
         * once and kept on the resource, done again only after a write to a weight it reads (a
         * training step, `setWeights`, a file). A resource's steps share what they keep: a
         * prediction's and an evaluation's. The values kept are counted by `gw.memory()` and freed
         * at the write, and a resource's memory limit takes them back first. They cost memory: a
         * model in bfloat16 keeps each weight's cast while it predicts (half the weights' bytes on
         * "vulkan" and "cuda", as many on "webgpu", WebGL and the CPU, which hold bfloat16 in 32
         * bits). Results are the same (bit for bit on the CPU). `plan()` lists what is kept.
         * Default: true.
         */
        hoisting?: boolean;
        /**
         * What to do when a GPU backend has no kernel at all for an op (after composite ops are
         * lowered), as for an op of a plugin with kernels for other backends: "error" (the
         * default) makes `model.create` reject with a CompileError that names the ops;
         * "resource:<id>" runs them on that resource of this instance instead: a "js" one on the
         * CPU, with the rest of the work the GPU leaves to the CPU; another ("wasm", another GPU)
         * each op as a step of its own there, values moving between the two through the host
         * (slow: for what would not run otherwise). The resource cannot be a "remote" one; in a
         * model on several resources it may be one of them, which then runs without a fallback.
         * On another instance's resource ("remote"), that instance runs them on its CPU,
         * whichever resource is named. The CPU backends have a kernel for every op and
         * need none, and work that a GPU backend puts on the CPU by design (float64, dtypes it
         * cannot calculate exactly, small work) needs none either. `model.diagnostics()` names
         * the ops a fallback runs ("op-on-fallback").
         */
        fallback?: "error" | `resource:${string}`;
        /**
         * The model's float dtype: every trained weight and every layer output in float32 (the
         * default) gets this float dtype instead ("float16", "bfloat16", "fp8_e4m3", ...), as
         * the uniform precision plan of `precision.apply` gives it: values are rounded to it, ops
         * calculate as they did, and the weights train through float32 masters. What a layer
         * chose for itself (a float64 weight, say) stays. A plan applied later overrides it
         * tensor by tensor; `precision.apply` takes it too, under its plan's own entries.
         * Weights in "int8" or "int4" are a plan's, not this option's. Default: "float32".
         */
        precision?: DTypeLike;
        /**
         * What the float sums of the model's matrix products (Dense layers, attention's
         * projections, their gradients) and forward convolutions (Conv2D layers; their gradients
         * sum in float64) are added up in. "float64" (the default): each sum in
         * doubles, rounded once when stored. "float32": every product and every addition rounded
         * to float32, as a GPU sums; the CPU backends then run products about twice as fast, and
         * their results are those of the interpreter with the same sums, bit for bit, though not
         * those of the default. Sums of float64 values and of integers are not affected. A
         * model's file keeps what its products sum in; given to `import`, it replaces that.
         */
        accumulate?: "float64" | "float32";
    }

    export interface TrainingOptions {
        /** `losses[i]` compares `outputs[i]` with `y[i]`. */
        losses: losses.Loss[];
        /** Default: none. */
        metrics?: metrics.Metric[];
        /** One weight per loss. Default: 1 for each. */
        lossWeights?: number[];
        optimizer: optimizers.Optimizer;
    }

    /**
     * One training step of a model with `phases`: what it minimises, what it trains, and with
     * which optimizer.
     */
    export interface Phase {
        /** Names the phase in messages and in the optimizer's saved state. Its own, without "/". */
        name: string;
        /**
         * What the phase minimises: layers (or `layer.output(index)`) of the model's graph whose
         * outputs are floats with the batch dimension first, one value per sample or more (their
         * mean): a custom layer that calculates a loss from other layers' outputs with the op
         * builder, as a `losses.Loss` does from an output and a target. The phase minimises the
         * mean over the batch of each, times its weight, added up, plus the terms that layers add
         * (`addLoss`, regularizers).
         */
        objectives: layers.Source[];
        /**
         * One weight per objective. Default: 1 for each. They can change while the model lives:
         * `Model.setObjectiveWeights`.
         */
        objectiveWeights?: number[];
        /**
         * Whether the phase trains a variable, by its name ("<layer name>/<variable name>"): the
         * gradient is taken for those alone, and every other variable is constant in this phase,
         * though the objectives may depend on it. Of the values a layer keeps while training
         * (BatchNormalization's running averages), the phase updates those it names. A variable
         * belongs to one phase at most; one that no phase names is never trained.
         */
        trains: (name: string) => boolean;
        /**
         * The phase's own optimizer, with a state of its own. With `accumulationSteps`, every
         * phase's optimizer has the same number: each phase adds up its gradients over that many
         * batches and updates at the end of the group, the phases in their order.
         */
        optimizer: optimizers.Optimizer;
        /**
         * On how many batches of a cycle the phase runs, a whole number above 0. Default: 1.
         * The phases' cycle spans as many batches as the largest `every` of the model, and a
         * phase runs on the last `every` batches of it: with `every: 5` on a critic and 1 on its
         * generator, the critic is updated on each of five batches (fresh data each time) and
         * the generator on the fifth, after the critic's fifth update, as WGAN's training does.
         * On a batch, the phases that run keep their order. Without it every phase runs on
         * every batch. The cycle follows the count of training steps: it goes on over epochs and
         * calls of `fit`, and a checkpoint resumes in its place. A phase's learning-rate
         * schedule and its `accumulationSteps` count the phase's own runs. `fit`'s losses of an
         * epoch are, for each objective, the mean over the batches its phase ran on (0 where it
         * ran on none, as in `onBatchEnd`'s logs of a batch it did not run on); `evaluate` and
         * `validationData` measure every objective on every batch. `metrics` count every batch
         * once, in the step of the first phase that runs on all of them. On several resources
         * as on one; in rounds (`syncEvery`) each resource keeps a place of its own in the
         * cycle, by the batches it is given. A file of a model with it is of format 4.
         */
        every?: number;
    }

    /**
     * A model that trains in phases: several training steps in one model, run in turn on every
     * batch, each seeing what the one before changed, as a GAN trains its discriminator and its
     * generator. It has no `losses` and no `optimizer`, and without `metrics` its data has no
     * targets: a sample is `{ x }`, and what a phase compares comes in through the model inputs.
     * `fit` and `evaluate` report one loss per objective, in the order of the phases (`evaluate`
     * each as the inference pass gives it); `earlyStopping` and `reduceOnPlateau` watching
     * "loss" watch their weighted sum, and a lowered learning rate is every phase's. It saves,
     * loads and resumes from a checkpoint as any model; `import` gives it no other losses,
     * metrics or optimizer. It runs on several resources as any model does: on each batch, every
     * phase's gradients are taken on the batch's shares and its update made on the primary, in
     * turn, so the results relate to one resource's as any model's do; in sections
     * (`distribution: "sections"`) each phase's step runs through the sections in turn, and with
     * `microbatches` each on the parts of the batch.
     */
    export interface PhasedModelOptions {
        inputs: layers.Layer[];
        /** What `predict` gives. */
        outputs: layers.Source[];
        /** The training steps, in the order they run on each batch. */
        phases: Phase[];
        /**
         * Each measures one of the model's `outputs` (its `output`, default the first) against a
         * target, as in any model. The dataset's loader then returns `y` beside `x`: one target
         * for each output that a metric measures, in the outputs' order, in the format the
         * metric takes (by default the output's shape and dtype); outputs without a metric have
         * no target. While training, a batch is measured before any phase's update of it (with
         * `Phase.every`, in the step of the first phase that runs on every batch). To
         * measure a value inside the model (a discriminator's score), make it an output.
         * Default: none, and no targets.
         */
        metrics?: metrics.Metric[];
        /**
         * true: every objective's value of a sample is multiplied by the `weight` that the
         * dataset's loader returns beside `x` (1 where it returns none), and the objective's mean
         * over a batch, in the phase's step and in the logs, is the weighted mean: the sum of
         * those products over the sum of the batch's weights (0 where every weight is 0), as a
         * loss with `divideBy: "weights"` has it. One rule for every objective: an objective has
         * no `divideBy`. An objective of several values per sample is first their mean; one that
         * itself takes a mean over the batch (a relativistic loss) has each sample's value of it
         * weighted, not what went into that mean. With accumulated gradients a batch weighs
         * the sum of its weights. Default: false.
         */
        sampleWeights?: boolean;
        /**
         * As `ModelOptions.generation`, for `generate` and `decoder`. The decoding pass goes
         * through the layers that the model's `outputs` depend on, and not through those that
         * only objectives read (a discriminator, a loss's layer), which need not work a step at a
         * time. With true, the outputs must depend on one model input, sequences
         * [batch, steps, ...]; the other inputs are the objectives' alone. Default: false.
         */
        generation?: boolean | GenerationOptions;
        /** Resource ids; the first is the primary. Default: a "js" resource, added if needed. */
        resources?: string[];
        compile?: CompileOptions;
        /** As `ModelOptions.distribution`. */
        distribution?: ModelOptions["distribution"];
    }

    export interface ModelOptions extends TrainingOptions {
        inputs: layers.Layer[];
        outputs: layers.Source[];
        /**
         * true: the losses multiply each sample's by the `weight` that the dataset's loader returns
         * beside `x` and `y` (1 where it returns none), and divide by what each loss's `divideBy`
         * says. A saved model keeps this, also with new losses. Default: false.
         */
        sampleWeights?: boolean;
        /**
         * true: the model also gets a decoding pass, which runs one step of its input at a
         * position, with the states the steps before left (attention's keys and values, a
         * recurrent layer's states), for `generate` and `decoder`. The model takes one input,
         * sequences [batch, steps, ...], and every layer must work one step at a time
         * (`layers.Layer.stepwise`, or a `decode` of its own): layers that treat each step on
         * its own; Embedding and PositionEmbedding; MultiHeadAttention and GroupQueryAttention
         * with `causal: true` of one sequence with itself, with a mask per position or without
         * one; SimpleRNN, LSTM and GRU with `returnSequences`, reading forwards, without a mask.
         * Anything else (Flatten, a convolution over the steps, attention that is not causal) is
         * refused by name. `{ input }`: the same for a model of several inputs that writes one
         * of them (an encoder–decoder: `GenerationOptions`). A saved model keeps it. With
         * `distribution: "sections"`, the decoding pass runs stage by stage on the sections,
         * each layer's states staying on the section that holds it between tokens. Default:
         * false.
         */
        generation?: boolean | GenerationOptions;
        /**
         * Resource ids; the first is the primary. Default: a "js" resource, added if needed.
         * Several resources share the work (data parallelism): each batch is split into shares,
         * as equal as can be, and each resource computes its share's gradients; they are
         * averaged, weighted by the shares' sizes, the primary alone updates the weights and
         * gives them to the others, so all hold the same ones. The resources may have different
         * backends (a GPU and the CPU). Results differ from one resource's only by the order of
         * additions, and where something depends on a batch as a whole: BatchNormalization's
         * statistics are a share's, and Dropout draws a share's own numbers. A metric's
         * accumulators are added up over the resources. predict() runs on the primary;
         * evaluate() splits its batches too. Saving, plan() and diagnostics() work as on one
         * resource (the latter two per resource). A resource of another instance ("remote") is
         * used as a local one. When a resource other than the primary is lost, the model's calls
         * reject with a `ResourceLostError` until it is removed (`backend.removeResource`);
         * then the model goes on without it, from the weights of the last step that finished.
         * `distribution` shares the work in other ways.
         */
        resources?: string[];
        compile?: CompileOptions;
        /** How several resources share the work. Default: equal shares, as `resources` says. */
        distribution?: DistributionMode | ReplicasOptions | SectionsOptions;
    }

    /**
     * - "replicas": every resource holds the whole model, and the library balances the load. A
     *   training batch is divided by the resources' measured speed, so that a slower one works on
     *   less of it, and one that would only hold the others up gets nothing. The batches of
     *   evaluate(), and calls of predict() made without waiting for each other, each go whole to
     *   a resource that is free. A resource that is lost, other than the primary, is done without.
     * - "sections": each resource holds a part of the layers, with their weights and optimizer
     *   state, so that a model may be larger than the memory of any one of them. The library
     *   divides the layers by what each resource can hold (the `memory` it was added with) and
     *   how fast it and its connection are. One section computes at a time, unless a batch is
     *   trained in parts (`SectionsOptions.microbatches`): sections give room, and with parts
     *   speed too. On the CPU backends the results are, bit for bit, those of one resource.
     * - "auto": the resources are measured (their speed, and their links),
     *   and a training step is estimated on the fastest resource with room for the model, as
     *   replicas (the fastest first) and in sections (where no resource has room), from the work
     *   of the model's layers at a batch of 32; the fastest is taken, and `distribution()` gives
     *   the estimates. A model on one resource leaves the others out.
     *
     * How a model is distributed is not saved with it: a checkpoint resumes in any mode.
     */
    export type DistributionMode = "replicas" | "sections" | "auto";

    export interface ReplicasOptions {
        mode: "replicas";
        /**
         * How a training batch is divided. "speed" (the default) measures the resources in the
         * first steps, tries the best division against the primary alone, and measures again now
         * and then; what it chooses depends on timing, so a training is then not repeatable to the
         * last bit. Where what a step computes depends on how its batch is divided (a
         * BatchNormalization's statistics), "speed" cuts each batch as "equal" does and gives
         * each resource whole parts, computed one after another: such a model trains as with
         * "equal" in every run. "equal" gives each the same, and numbers, one per resource, their
         * proportions (0: no training, only evaluation and predictions).
         * The primary, the first resource, updates the weights. With "speed", where another
         * resource alone would train faster as the primary (the exchange of gradients and weights
         * with it, as its measured `link` prices, no longer needed), the primary moves there
         * before the next epoch, with every variable and the optimizer's state, and
         * `distribution()` lists it first. The first resource then keeps a copy of them after
         * every epoch: if the moved primary is lost, it takes over from that copy, and the epoch
         * that was running starts again (its steps count again in the step count).
         */
        shares?: "speed" | "equal" | number[];
        /**
         * What a lost resource other than the primary does to training: "continue" (the default)
         * goes on without it, its share computed by the others; "error" rejects with an
         * `errors.ResourceLostError`, as a model without `distribution` does, until it is removed.
         */
        onLost?: "continue" | "error";
        /**
         * Rounds: with a number above 1, or "auto", each resource trains whole batches alone,
         * with an optimizer state of its own, and after every round of `syncEvery` batches per
         * resource their weights (and batch normalization's statistics) are averaged, weighted by
         * the samples each trained on, and given to all; a batch goes to whichever resource is
         * free, so a faster one trains on more. A round costs one exchange of the weights instead
         * of one of gradients and weights per batch, which pays for small models on fast machines.
         * "auto" makes a round as long as it must be for that exchange to take at most 15% of it,
         * and at most a tenth of an epoch. It is not the same training as one resource's: the
         * averaged model differs from the one a single resource would reach (see the distribution
         * plan for what it costs in accuracy). Not with `shares`, nor with gradient accumulation.
         * 1 divides every batch among the resources, as one resource would train it. Default:
         * "auto", but 1 where `shares` or `gradientDType` is given, or the optimizer accumulates
         * gradients (`accumulationSteps` above 1), which all divide a batch.
         */
        syncEvery?: number | "auto";
        /**
         * The dtype gradients travel in, where a batch is divided (`syncEvery` 1): "float16",
         * "bfloat16", "fp8_e4m3" or "fp8_e5m2". Each resource rounds its gradients to it before
         * they go to the primary, half or a quarter of float32's bytes, and adds what the rounding
         * left to its next gradients, so that rounding errors do not add up (each keeps those
         * residuals, as optimizer state). Weights still travel as they are. It changes the
         * results a little. Default: none (gradients in their own dtype).
         */
        gradientDType?: "float16" | "bfloat16" | "fp8_e4m3" | "fp8_e5m2";
    }

    export interface SectionsOptions {
        mode: "sections";
        /**
         * Layer name -> the id of the resource that holds it. The library places the others. A
         * Nested layer's name places every layer of the model it holds ("backbone/dense_1" as
         * "backbone" is), but one named for itself.
         */
        layers?: Record<string, string>;
        /**
         * The batch size the memory is planned for: the largest the model will get. Default: 32.
         * create() rejects where the sections do not fit on the resources with it.
         */
        batch?: number;
        /**
         * The parts a training batch is cut into: every part's forward and backward pass starts at
         * once, and each section takes the parts' stages as they come, so that the sections work
         * at the same time (the first on the second part while the next works on the first). The
         * parts' gradients are averaged, weighted by their sizes, and the weights updated once.
         * Batches of evaluate() and calls of predict() are cut into parts too. With more than 1
         * the results differ from one resource's by the order of additions, and
         * BatchNormalization and Dropout work per part. "auto": as many as make the shortest step
         * by the sections' measured speeds and links (each part costs a round trip). Default:
         * 1 (one section computes at a time, bit for bit as on one resource on the CPU).
         */
        microbatches?: number | "auto";
    }

    /** What a resource does for a model on several (`Model.distribution`). */
    export interface ResourceWork {
        resource: string;
        /** Replicas: its part of a training batch now, from 0 to 1. */
        share?: number;
        /**
         * Replicas with the shares "speed": the seconds its part of a step takes, `fixed` however
         * small it is and `each` more per sample; null before it is measured. Where batches are
         * cut in equal parts, one size is measured: `fixed` is 0, and `each` holds it.
         */
        cost?: { fixed: number; each: number } | null;
        /** Replicas: whether the first steps, which measure, still run. */
        measuring?: boolean;
        /**
         * Replicas: how many batches of evaluations and predictions it has computed; in rounds,
         * the training batches too.
         */
        jobs?: number;
        /** Rounds: the batches per resource in a round now (`ReplicasOptions.syncEvery`). */
        syncEvery?: number;
        /** Sections: the names of its layers. */
        layers?: string[];
        /** Sections: the bytes it was planned to take, at `SectionsOptions.batch`. */
        memory?: number;
        /** Sections: the parts a batch is cut into (`SectionsOptions.microbatches`, chosen for "auto"). */
        microbatches?: number;
    }

    export interface Distribution {
        /** "single" for a model on one resource. */
        mode: "single" | "replicas" | "sections";
        /** The primary first; of a model in sections, in the order of its layers. */
        resources: ResourceWork[];
        /**
         * With distribution "auto": the seconds of a training step at a batch of 32 that each
         * mode was estimated at, Infinity where it does not fit or cannot be.
         */
        estimates?: { single: number; replicas: number; sections: number };
    }

    /**
     * `losses`, `lossWeights`, `metrics` and `optimizer` replace the saved ones; new loss
     * weights default to 1. A model whose optimizer could not be saved (a class of your own,
     * or a learning rate given as a function) needs `optimizer` to train; without it, it
     * predicts and evaluates. An `optimizer` that replaces a saved one trains with its own
     * learning rate, not one that `reduceOnPlateau` had lowered.
     */
    export interface ImportOptions extends Partial<TrainingOptions> {
        /** As for create(); a checkpoint resumes on any number of resources. */
        resources?: string[];
        compile?: CompileOptions;
        /** As for create(). */
        distribution?: DistributionMode | ReplicasOptions | SectionsOptions;
        /** The file's format. Default: told from its first bytes. */
        format?: "gradweaver" | "onnx" | "keras" | "hdf5" | "tfjs";
        /**
         * Of an ONNX file, the sizes of its inputs' named dimensions other than the batch (a
         * sequence length, say), by input: `{ tokens: [null, 128] }`, the batch first as null.
         * A model has one size for them; an input that names one without it is refused, with
         * this option in the message.
         */
        shapes?: Record<string, (number | null)[]>;
        /**
         * Of an ONNX file, which of its weights (the initializers it computes with) train: true
         * (the default), false, or a function of the initializer's name. BatchNormalization's
         * running averages never do.
         */
        trainable?: boolean | ((name: string) => boolean);
        /**
         * Of an ONNX file whose tensors are in a file beside it (ONNX's external data,
         * `model.onnx.data`, past protobuf's 2 GB), what gives that file by its name: a
         * Uint8Array or a Blob (read where each tensor is). Of TensorFlow.js's model.json, what
         * gives each of its weights' shards by name ("group1-shard1of1.bin").
         */
        files?: (name: string) => Uint8Array | Blob | Promise<Uint8Array | Blob>;
        /**
         * Of an ONNX file, the layout of its image inputs (those a convolution, a pool or a batch
         * normalization reads): "first" (the default), the file's, channels first where it has
         * them so (`[batch, channels, ...sizes]`, PyTorch's); "last", channels last
         * (`[batch, ...sizes, channels]`), as GradWeaver's layers take images. Either way the
         * model computes channels last inside, and "last" spares the transpose of the input.
         */
        channels?: "first" | "last";
        /**
         * Of an ONNX file, the outputs the model gives, by their names in the file and in this
         * order. Default: all of them. The nodes that none of them needs are not read, so a part
         * of the file the import cannot read (a pooled output computed with a `Range` over the
         * batch, say) is left out by not naming its output.
         */
        outputs?: string[];
    }

    /** A loss is the mean over the epoch's samples: where they or their classes have weights, as the loss's `divideBy` says. */
    export interface Logs {
        /** One per loss; of a model with phases, one per objective, in the phases' order. */
        losses: { train: number[]; val: number[] };
        metrics: { train: number[]; val: number[] };
        /** The learning rate of the epoch's last step (of a model with phases, its first phase's). */
        learningRate: number;
    }

    export interface WeightsOptions {
        /**
         * Which weights the model calculates with. "declared" (the default): each variable in
         * its own dtype, as every forward pass uses it and as it is saved; for a variable with
         * master weights, the master rounded to that dtype. "master": the masters themselves
         * (`ops.Variable.masterDType`), unrounded. A model without master weights gives the
         * same results either way. "average": the running average of each weight that an
         * optimizer with `ema` trains, in the weight's place (before the first update, the
         * weight itself); `getWeights` gives them as they are kept. A model without such an
         * optimizer refuses it. On several resources the averages are the primary's, which
         * updates the weights, and an evaluation gives each other resource a copy of them for
         * its pass (so does a resource of another instance for itself); in rounds they are
         * averaged with the weights after each round; in sections each section reads those of
         * its own weights.
         */
        weights?: "declared" | "master" | "average";
    }

    export interface ImportWeightsOptions {
        /**
         * True (the default) requires the same weights in the file and in the model, and lists
         * what differs; false copies those that match. Shapes must be equal either way.
         */
        strict?: boolean;
        /**
         * Of a safetensors file or a PyTorch file (`torch.save`'s, `.pt`), how its tensors are
         * laid out. "gradweaver" (the default): as
         * this library and Keras shape weights, which is also how the PyTorch export writes
         * them, at keys "<layer name>.<variable name>" ("." for each "/"; or as Python
         * identifiers, as the export writes names that are not). "pytorch": as the `torch.nn`
         * modules that do a layer's work hold them in their `state_dict`, converted by layer
         * type: Linear (Dense; GPT-2's Conv1D with `conv1d`), Conv1d to Conv3d (and their
         * depthwise layers, with `groups`), ConvTranspose1d to ConvTranspose3d, BatchNorm,
         * LayerNorm, GroupNorm, RMSNorm, Embedding, MultiheadAttention (`batch_first=True`; or
         * GPT-2's attention, its `c_attn` and `c_proj`, whose saved masks are passed over), RNN,
         * LSTM and GRU (layer 0, and both directions under Bidirectional; a GRU with
         * `resetAfter: true`; both biases kept with `recurrentBias: true`, else summed), and a
         * parameter of no module (LayerScale, ClassToken, PositionEmbedding: at the layer's key),
         * each also inside TimeDistributed. A layer of another type is missing, unless its class
         * declares `pytorchLayout` (see `layers.Layer`). The conversion needs the layer
         * types, so a model loaded from a file refuses it: read such a file with
         * `data.readTensors` and set the weights with `setWeights`. Equal weights do not
         * mean equal settings: PyTorch's normalizations use an epsilon of 1e-5 where ours default
         * to 0.001, and its BatchNorm's `momentum=0.1` is our `momentum: 0.9` (ours defaults to
         * 0.99), its running variance unbiased (`movingVariance: "unbiased"`).
         * "source": for a model imported from an ONNX file, each weight at the name of the
         * initializer it came from, laid out again as the import laid it out: later weights of
         * the same tool's export, or a `.pt` state dict of the module it was exported from (but
         * where the exporter folded BatchNorm into a convolution, as PyTorch's does by default:
         * those weights hold the folded values, which a state dict does not; `optimize=False`
         * keeps them apart).
         * "keras": of Keras 3's weights (a .keras file's, or a .weights.h5), the only layout they are
         * read in: each layer takes the weights of the Keras layer of its name (a layer whose weights
         * are in its parts, a recurrent layer's cell or attention's projections, of the group Keras
         * keys by its class, counted in the model's order of layers), in Keras's order (a depthwise
         * kernel and attention's projections reshaped).
         */
        layout?: "gradweaver" | "pytorch" | "source" | "keras";
        /**
         * Of a safetensors or PyTorch file, layer name -> the prefix of the keys of its weights, such as
         * `{ conv_1: "features.0" }`; "" for a module saved on its own, whose keys have none.
         * Default: each layer's own name. The layers of a model in a Nested layer are under the
         * Nested layer's ("backbone.dense_1"), and its name gives their prefix (`{ backbone:
         * "features" }`, or "" for the model saved on its own); a name of one of them
         * ("backbone/dense_1") wins over it.
         */
        names?: Record<string, string>;
        /**
         * Of the "pytorch" layout, the Dense layers whose modules are transformers' Conv1D, as
         * GPT-2's are: true for all of them, or their names. A Conv1D's weight is [in, out], a
         * Dense kernel as it is, where nn.Linear's is [out, in] and is transposed; a square
         * matrix cannot tell which, so the option says. (GPT-2's attention is told by its
         * `c_attn` alone.) Default: false, none.
         */
        conv1d?: boolean | string[];
        /**
         * The file's format. Default: told from its first bytes. An ONNX file's initializers are
         * read at their names with "." for each "/", as the layouts look for them: those of a
         * model's own ONNX export come back into a model of the same layers.
         */
        format?: "gradweaver" | "safetensors" | "pytorch" | "sharded" | "onnx" | "keras" | "hdf5" | "npz";
        /** Of a PyTorch checkpoint, where its state dict is; see `data.ReadTensorsOptions.key`. */
        key?: string;
        /**
         * Of a sharded checkpoint's index, what gives each shard, or of an ONNX file, its external
         * data; see `data.ReadTensorsOptions.files`. `strict` checks the model against every shard
         * together.
         */
        files?: (name: string) => ModelSource | Promise<ModelSource>;
    }

    export interface GetWeightsOptions extends WeightsOptions {
        /** The weights to read, by name ("<layer name>/<variable name>"). Default: all. */
        names?: string[];
    }

    /** A weight of a model, as `Model.summary` lists it. */
    export interface WeightSummary {
        /** "<layer name>/<variable name>", as `getWeights` and `setWeights` name it. */
        name: string;
        shape: Shape;
        /** The dtype it was declared in; one with a master is kept and trained in a wider one. */
        dtype: DType;
        trainable: boolean;
    }

    export interface LayerSummary {
        name: string;
        /**
         * The kind of layer: "dense", "conv2d", or a class's own `typeName`. Null for a model made
         * by `model.import` or `precision.apply`: a saved model does not hold it.
         */
        type: string | null;
        /** One shape per output, the batch dimension as "batch" (a multiple of it as "batch*4"). */
        outputShapes: (number | string)[][];
        /** The number of values in `weights`. */
        parameters: number;
        /** Its weights. One that several layers use is listed with the first of them alone. */
        weights: WeightSummary[];
    }

    /** What `Model.summary` gives. `String(summary)` is a table, to print. */
    export interface Summary {
        /**
         * The layers, inputs included, each after those that feed it. A loaded model has no layer
         * that calculates nothing (a Dropout with the rate 0): it leaves nothing in a file.
         */
        layers: LayerSummary[];
        /** The number of values in all weights; shared ones count once. */
        parameters: number;
        /** How many of them the optimizer trains. */
        trainableParameters: number;
        toString(): string;
    }

    export interface EvaluationLogs {
        losses: number[];
        metrics: number[];
    }

    /** The value that `earlyStopping` or `reduceOnPlateau` watches, epoch by epoch. */
    export interface MonitorOptions {
        /**
         * "loss" (the default): the losses times their `lossWeights`, added up; or the `name` of
         * one of the model's metrics. The value on `validationData`, or without it on the
         * training data.
         */
        monitor?: string;
        /**
         * Whether a smaller ("min") or a larger value ("max") is better. Needed for a metric;
         * "min" by default for the loss. NaN and infinity are never better.
         */
        mode?: "min" | "max";
        /** By how much a value must be better for `patience` to count afresh. Default: 0. */
        minDelta?: number;
    }

    export interface EarlyStoppingOptions extends MonitorOptions {
        /** Training stops after this many epochs in a row without a better value. */
        patience: number;
        /**
         * true (the default): however `fit` ends, after its last epoch, by `patience` or by the
         * `signal`, the model has the weights of the epoch with the best value, also where that
         * is less than `minDelta` better. A copy of the weights is kept on the host for it. The
         * optimizer's state stays that of the last step, and so do the weights if `fit` rejects,
         * or no epoch had a value that counts. false: the weights of the last step, and no copy.
         */
        restoreBestWeights?: boolean;
    }

    export interface ReduceOnPlateauOptions extends MonitorOptions {
        /** The rate is lowered after this many epochs in a row without a better value. Default: 10. */
        patience?: number;
        /** What the learning rate is multiplied by, above 0 and below 1. Default: 0.1. */
        factor?: number;
        /** The rate is not lowered below this. Default: 0. */
        minLearningRate?: number;
    }

    export interface FitOptions {
        epochs: number;
        validationData?: data.Dataset;
        /** Stops training once a value no longer gets better, and keeps the best weights. */
        earlyStopping?: EarlyStoppingOptions;
        /**
         * Lowers the learning rate when a value no longer gets better: the optimizer's, be it a
         * number, a schedule or a function. The rate stays lowered in later calls of `fit`, and a
         * checkpoint keeps it; what was counted starts afresh in every call. Both act before
         * `onEpochEnd`, so a checkpoint saved there has the next epoch's rate.
         */
        reduceOnPlateau?: ReduceOnPlateauOptions;
        /**
         * Stops training before the next step. `fit` then resolves with the epochs finished
         * so far: an epoch counts if all of its steps have run, including those of
         * `validationData`. A signal that is aborted already trains nothing.
         */
        signal?: AbortSignal;
        /**
         * `fit` waits for a callback that returns a Promise. Calls on the model are queued,
         * except while `fit` waits for a callback: then they run at once, so a callback can
         * `evaluate`, `predict`, `getWeights`, `setWeights`, `setObjectiveWeights` or `dispose` (which stops the training like the signal).
         *
         * `onBatchEnd` gets the losses of that batch, and the metrics of the epoch so far,
         * and sees the model as that batch left it. On a GPU it therefore makes every step wait
         * for its results before the next one starts; without it, a step's work reaches the GPU
         * while the losses of the step before are read back, which trains faster.
         */
        callbacks?: {
            onEpochEnd?: (epoch: number, logs: Logs) => void | Promise<void>;
            onBatchEnd?: (batch: number, logs: EvaluationLogs) => void | Promise<void>;
        };
    }

    /** An option that the chosen `format` does not use is refused with a TypeError. */
    export interface ExportOptions {
        /**
         * Default: "gradweaver", one file "model.gw". "pytorch" writes two files: "model.py", a
         * PyTorch module (a class Model(nn.Module) with one submodule per layer, and a
         * `load(path)` that makes one with the weights), and "model.safetensors", its weights.
         * Its forward() is the model's inference pass, what `predict()` computes, with images
         * channels last; trained weights are parameters, so it can be trained on in PyTorch.
         * Every dtype that PyTorch has can be exported (int4 codes of a quantized model are
         * kept in int8); a model that calculates in a dtype PyTorch lacks, or that uses an op
         * of training steps only, is refused. Takes `quantize`, not `optimizer`. "onnx": one
         * file, "model.onnx", of what `predict()` computes, which ONNX Runtime runs: its inputs
         * channels last, as `predict()` takes them, the batch the symbolic dimension "batch". A
         * weight or value of a dtype ONNX lacks is refused by name. Past protobuf's 2 GB, the
         * tensors' data goes to a second file, "model.onnx.data" (ONNX's external data), which
         * the callback gets after "model.onnx". Takes `opset` and `quantize`. "keras": one file,
         * "model.keras", which Keras 3's `keras.saving.load_model()` reads: the model's layers as
         * Keras's configuration (each under its Keras class, with its options), their weights in
         * Keras's layout; no compile settings. It needs the model's layers, so a model imported
         * from a GradWeaver or an ONNX file is refused, and so is one with a Nested layer; a layer
         * or an activation Keras has no counterpart for, by name. Takes no option. "tfjs": TensorFlow.js's layers format, which
         * `tf.loadLayersModel()` reads: "model.json" (the model's Keras configuration and its
         * weights' manifest), then "group1-shard1of1.bin" (the weights); the same layers as "keras",
         * but those whose weights TensorFlow.js keeps in parts (Bidirectional, TimeDistributed,
         * MultiHeadAttention). Takes no option.
         */
        format?: "gradweaver" | "pytorch" | "onnx" | "keras" | "tfjs";
        /**
         * Make a checkpoint, from which training resumes exactly: also save the optimizer's
         * state and settings, the float32 masters of narrow weights, and the training
         * counters, with what `reduceOnPlateau` has lowered the learning rate by. A scaled weight (`ops.Variable.dtype`) is saved by its master, where a
         * model file holds its codes and scales. Default: false.
         */
        optimizer?: boolean;
        /**
         * Save the matrices and kernels (trained weights of two dimensions or more, in float16,
         * float32 or float64, that a matrix product, a convolution or an embedding reads: not a
         * bias, a normalization's parameters or positions, of however many dimensions) as integer codes with one scale per channel of the last axis
         * (symmetric, see `ops.quantize`): a file about 4 ("int8") or 8 ("int4") times
         * smaller, whose model calculates with the values the codes stand for, and trains only
         * its other weights. Biases, normalization parameters and narrow weights are saved as
         * they are, and scaled weights keep their own codes. Not with `optimizer: true`. In an
         * ONNX file, codes and scales with `DequantizeLinear`; int4 needs opset 21, to which an
         * export without `opset` is raised, while one with an `opset` below 21 writes the codes
         * as int8 (the same values): either is noted in `diagnostics()` (a note of the model,
         * which the next export replaces). ONNX Runtime computes the file exactly at its basic
         * optimizations; at its highest, the default, it runs a `DequantizeLinear` and a `MatMul`
         * as integer kernels of its own, which approximate. Default: none.
         */
        quantize?: "int8" | "int4";
        /**
         * Of "pytorch": the file of the weights. "safetensors" (the default): "model.safetensors",
         * which model.py's `load()` reads with the safetensors package. "pt": "model.pt", as
         * `torch.save(state_dict)` writes one, which `load()` reads with
         * `torch.load(path, weights_only=True)`: PyTorch alone is needed.
         */
        weights?: "safetensors" | "pt";
        /** Of "onnx": the ONNX opset the file is written in, from 17 to 23. Default: 18. */
        opset?: number;
        /**
         * Of every format: true writes each weight as its running average (an optimizer's
         * `ema`), so that the file's model predicts as `predict` with `{ weights: "average" }`
         * does. Not in a checkpoint (`optimizer: true`), which holds the weights and their
         * averages both. Default: false.
         */
        average?: boolean;
    }

    export interface PlanNode {
        op: string;
        layer: string;
        kernel: string;
        /** The dtype the result is stored in. */
        dtype: DType;
        /**
         * The dtype the kernel calculates in. If it differs from `dtype`, the narrow dtype
         * only saves storage for this op on this device; if it is the same, the op runs in it natively.
         */
        computeDType: DType;
        /**
         * The dtype the kernel sums in, where it sums (a product, a reduction): on a CPU,
         * float64 for floats, or float32 for a product that sums in it (`accumulate`). As the
         * kernel declares it (`backend.KernelDefinition.dtypes`) otherwise.
         */
        accumulateDType: DType;
        layout: string;
    }

    export interface Plan {
        nodes: PlanNode[];
        /** Planned peak device memory, in bytes: that of `nodes` and of `kept`. */
        peakMemory: number;
        /**
         * The units of the step's work on its weights alone, kept between its runs and done again
         * only after a write to a weight they read (`CompileOptions.hoisting`): empty where there
         * is none, or with `hoisting: false`.
         */
        kept: PlanNode[];
        /** The bytes that the values of `kept` hold on the resource now: 0 before a run, or after a write frees them. */
        keptMemory: number;
    }

    /**
     * What a code of a `Diagnostic` means:
     * - "dtype-widened": `dtype` is calculated in the wider `computeDType` (and stored as
     *   `storageDType`, where the device says) and each result is brought back to `dtype`:
     *   the results are `dtype`'s, the speed is `computeDType`'s.
     * - "dtype-on-host": the device cannot hold `dtype` (float64 on a GPU), so the work on it
     *   runs on the host, and values move between the device and the host.
     * - "op-on-host": the device has no kernel for `ops` on `dtype` (on a GPU: their exact
     *   result could need more than 32 bits on the way), so they run on the host.
     * - "op-on-fallback": the device's backend has no kernel for `ops`, so they run on
     *   `fallback`, the resource of `compile.fallback`, values moving between the two through
     *   the host.
     * - "master-weights" (an info): `variables` of `dtype` are kept and trained in
     *   `masterDType`, and every forward pass uses them rounded to `dtype`.
     * - "many-ops" (a warning): a layer is more than 10,000 ops in a pass, which is slow to
     *   compile and to run: a recurrent layer unrolled over long sequences (a SimpleRNN, a GRU
     *   without resetAfter or a bias, activations of one's own; `layers`).
     * - "kernel-missing", "kernel-not-found", "kernel-not-usable", "kernel-not-applicable": the
     *   errors of kernel selection and of the compile option `kernels`.
     * - "export-opset-raised", "export-codes-widened" (infos of the model, after an ONNX export):
     *   its int4 weights raised the file's opset to 21, or were written as int8 codes.
     * - "import-int64-input" (an info of an imported ONNX model): an input the file declares
     *   int64 takes int32 here, which GradWeaver has in its place.
     * - "import-compile-skipped" (a warning of an imported Keras model): the file's compile
     *   settings hold a loss, a metric or an optimizer not read, so the model predicts; import it
     *   with losses and an optimizer of your own to train it.
     * - "resource-idle" (an info of a model with `distribution: "replicas"`): the resource gets
     *   no part of a training batch, since a part there would make a step longer; the message
     *   says what a part costs there, as measured.
     */
    export type DiagnosticCode =
        | "dtype-widened" | "dtype-on-host" | "op-on-host" | "op-on-fallback" | "master-weights" | "many-ops"
        | "kernel-missing" | "kernel-not-found" | "kernel-not-usable" | "kernel-not-applicable"
        | "export-opset-raised" | "export-codes-widened" | "import-int64-input" | "import-compile-skipped" | "resource-idle"
        | (string & {});

    /**
     * Something the compiler has to tell about a model on a resource, or something to tell about
     * the model itself, of how it was made (an import's: what it converted, and how), which has
     * no `resource` and is listed on every resource.
     */
    export interface Diagnostic {
        /**
         * "error": the model cannot run there. "warning": it runs, but not as its dtypes
         * suggest, or slowly (a layer of many ops, "many-ops"). "info": the same, caused only by built-in parts (losses, metrics and the
         * optimizer keep small sums in float64), or a choice that needs no action (master
         * weights).
         */
        level: "error" | "warning" | "info";
        /** Stable, for code that filters; see `DiagnosticCode`. */
        code: DiagnosticCode;
        /** One sentence for people. */
        message: string;
        /** The resource it is about; none for a note about the model itself. */
        resource?: string;
        /** The dtype it is about. */
        dtype?: DType;
        /** "dtype-widened": the dtype it is calculated in. */
        computeDType?: DType;
        /** "dtype-widened": the dtype the device stores it in, where the device says. */
        storageDType?: DType;
        /** "master-weights": the dtype the variables are kept and trained in. */
        masterDType?: DType;
        /** "master-weights": the variables. */
        variables?: string[];
        /** "op-on-fallback": the resource that runs `ops`. */
        fallback?: string;
        /** The ops concerned. */
        ops: string[];
        /** Where they come from: layer names, "loss:<name>", "metric:<name>", "optimizer". */
        layers: string[];
    }

    export class Model {
        /** Use `model.create` or `model.import`. */
        private constructor();
        /** Resolves to one `Logs` entry per finished epoch. */
        fit(dataset: data.Dataset, options: FitOptions): Promise<Logs[]>;
        /**
         * Measures the model on a dataset. With `{ weights: "master" }`, it uses the float32
         * masters of variables with master weights instead of their rounded values; the
         * difference shows what the narrow dtypes cost.
         */
        evaluate(dataset: data.Dataset, options?: WeightsOptions): Promise<EvaluationLogs>;
        /**
         * Inputs include the batch dimension. Pass and receive arrays for several inputs or
         * outputs. An input that the outputs do not depend on (a GAN's real images, which only
         * its objectives read) may be `null` in the array, and where the outputs depend on one
         * input alone, that tensor may be given without an array, which resolves to the first
         * output; `null` in the place of an input the outputs depend on is a `TypeError` that
         * names it. (`fit` and `evaluate` take every input: their losses, objectives and metrics
         * may read them all.) `options` as for `evaluate`. The outputs are where the inputs are: on the
         * primary resource when it is a GPU and every input is on it (`data.Tensor.to()`), with
         * no copy through the host either way; else on the host, and an input on another
         * resource is read back first. Calls made without waiting for each other overlap on a
         * GPU: the next is sent while the results of the one before come back, with the same
         * results as calls made one by one.
         */
        predict(input: data.Tensor, options?: WeightsOptions): Promise<data.Tensor>;
        predict(inputs: (data.Tensor | null)[], options?: WeightsOptions): Promise<data.Tensor[]>;
        /**
         * Writes tokens after a prompt, one at a time, with a model created with `generation`
         * whose input written is tokens [batch, steps] and whose first output is their scores
         * [batch, steps, tokens]. A token costs one step of the decoding pass: attention looks at
         * the keys and values of the earlier ones, kept on the primary resource. Of a model that
         * writes one of several inputs, `options.inputs` are the others, held. The prompt runs
         * as one inference pass where every state can start from it (a model without recurrent
         * layers). Once the context (the input's steps) is full, it starts again from the last
         * half of the text, so text longer than the context differs from what a window moved by
         * one token would write. A prompt is an array of tokens, or several arrays of one length;
         * resolves to the tokens written after it: an array, or one per prompt. Runs on the
         * primary resource. With `beams`, a beam search writes what transformers' `generate()`
         * with `num_beams` writes: each prompt's best finished sequence.
         */
        generate(prompt: ArrayLike<number>, options: GenerateOptions<number>): Promise<number[]>;
        generate(prompts: ArrayLike<number>[], options: GenerateOptions<(number | null)[]>): Promise<number[][]>;
        /**
         * The steps of generation without the choice of tokens, for one's own (beam search,
         * output held to a grammar): a `Decoder` of this model, which must have been created with
         * `generation`. Free it with `dispose()`.
         */
        decoder(): Decoder;
        /**
         * Saves the model: the graph that its layers, losses and metrics made, and every
         * weight in its own dtype (a narrow weight is saved narrow, as every forward pass and
         * `evaluate` used it). The backward pass and the optimizer's update are built again
         * when it is loaded. Loading needs none of the layer classes.
         */
        export(callback: ChunkCallback, options?: ExportOptions): Promise<void>;
        /**
         * Copies weights from a saved model, a safetensors file or a PyTorch file (`torch.save`'s,
         * read with no Python) into this one, matched by variable name ("<layer name>/<variable
         * name>"; in a safetensors or PyTorch file see `ImportWeightsOptions`), to reuse trained
         * layers. A PyTorch file that does not fit GradWeaver's layout but fits PyTorch's is
         * refused with a message that says so. The format is told by the file's first
         * bytes. Shapes must be equal; dtypes are converted. A weight that the file holds as int8
         * or int4 codes with scales (a quantized export, or a weight a precision plan made "int8"
         * or "int4") gets the values they stand for. Everything the file says of its weights is
         * checked before a weight is set; then each is set as soon as it is read, so that the host
         * holds one at a time (on a GPU none is kept on the host), and a file that ends part of
         * the way through leaves those before its end set. Optimizer state is not touched.
         */
        importWeights(source: ModelSource, options?: ImportWeightsOptions): Promise<void>;
        /**
         * Copies of the weights, tensors on the host by variable name, which the caller frees:
         * what a model file holds as weights, the averages of BatchNormalization included, without
         * optimizer state and metrics. With `{ weights: "master" }`, each as it is kept and
         * trained, unrounded: those, given to `setWeights`, bring the model's weights back
         * exactly. By default, each as every forward pass uses it: a narrow weight in its own
         * dtype, and a scaled one ("int8" or "int4" with a master) as the float values its codes
         * stand for.
         */
        getWeights(options?: GetWeightsOptions): Promise<Record<string, data.Tensor>>;
        /**
         * Copies the values of tensors, on the host or on a GPU, into the weights they are named
         * after. Shapes must be equal; dtypes are converted to the one each weight is kept in (a
         * scaled weight takes float values, not codes). The tensors stay the caller's. A name the
         * model does not have is an error, and then nothing is set. `strict` (default false)
         * requires every weight to be given. Optimizer state is not touched.
         */
        setWeights(values: Record<string, data.Tensor>, options?: { strict?: boolean }): Promise<void>;
        /**
         * Of a model with `phases`: sets the weights of the objectives of the phases named, one
         * number per objective of each (`{ generator: [0.01, 0.005, 1] }`); the other phases keep
         * theirs. Every training step after it uses them: between calls of `fit`, or from one of
         * its callbacks (ESRGAN trains on the pixels alone first, then on all its objectives).
         * Nothing is built or compiled again, since a step is fed the weights; the optimizers
         * keep their state; a saved model and a checkpoint hold the weights as they are, and
         * `earlyStopping` watching "loss" sums with them. A weight of 0 costs what any weight
         * costs: the objective is still computed, differentiated and reported, its gradient
         * times 0 (so a value that is not finite there still reaches the weights). A phase or a
         * count that does not fit is an error, and then nothing is set. A model with `losses`
         * has none to set: its `lossWeights` are constants of its training step.
         */
        setObjectiveWeights(weights: Record<string, number[]>): Promise<void>;
        /** The layers, their output shapes and weights, and the number of parameters. */
        summary(): Summary;
        /**
         * Shows what the compiler chose for the training step on a resource (default: the
         * primary resource), or for the prediction step of a model that cannot train, and the
         * memory that step needs for the batch size of the last training step (1 before any
         * training).
         */
        plan(resourceId?: string): Plan;
        /**
         * What the compiler has to tell about the model on a resource (default: the primary
         * one), over all its steps: warnings first, then infos. For example, that fp8_e4m3 is
         * calculated in float32 there, or that float64 runs on the host of a GPU. A model with
         * errors is not created: `model.create` rejects with an `errors.CompileError` that
         * lists them. The notes about the model itself (of an import, without a `resource`) are
         * listed with each resource's own; they are not saved by `export`.
         */
        diagnostics(resourceId?: string): Diagnostic[];
        /** How the model's resources share its work now: each one's share, or its layers. */
        distribution(): Distribution;
        /**
         * Frees weights, optimizer state and executables on every resource, and gives the
         * model's layers back for use in another model. Safe to call more than once, and
         * after a resource of the model was removed. Called from a callback of `fit`, it
         * stops the training: the layers are given back at once, the memory once `fit` has
         * ended. An `evaluate` that is running then rejects.
         */
        dispose(): Promise<void>;
        [Symbol.asyncDispose](): Promise<void>;
    }

    /**
     * `ModelOptions.generation` of a model that writes one of several inputs: a translator writes
     * its target, given its source. The model's other inputs are held: given once per sequence,
     * whole (`GenerateOptions.inputs`, `Decoder.feed`), as `Model.predict` takes them. What
     * depends on them alone (an encoder, a source's padding mask) runs once per sequence, and not
     * in the decoding pass, which reads what it gives as it is. MultiHeadAttention and
     * GroupQueryAttention then also work one step at a time as an attention of the steps to held
     * sequences (an encoder's output), not causal, with a held mask per position or without one:
     * their keys and values are projected once per sequence. Every output must depend on the
     * input written. A saved model keeps which input is written, in a file that versions before
     * it do not read.
     */
    export interface GenerationOptions {
        /** The input written, step by step: a layer of `inputs`, or its name. */
        input: layers.Layer | string;
    }

    /** The options of `Model.generate`; `Written` is what `onToken` is given. */
    export interface GenerateOptions<Written = number> {
        /** How many tokens to write, at most. */
        length: number;
        /**
         * What the scores are divided by before the softmax: below 1 the likely tokens get
         * likelier, above 1 less so. 0 takes the best token every time. Default: 1.
         */
        temperature?: number;
        /** Draws only among the `topK` best tokens. Default: 0, all of them. */
        topK?: number;
        /**
         * Draws only among the fewest best tokens whose probabilities add up to `topP` at least
         * (nucleus sampling). Default: 1, all of them.
         */
        topP?: number;
        /** The draws are the same for the same seed, on every backend. Default: 0. */
        seed?: number;
        /**
         * Beam search with this many beams, as transformers' `num_beams` without sampling: the
         * prompt runs once, and each step keeps the best continuations of every beam by the sum
         * of their tokens' log-probabilities, until the best finished sequences cannot improve.
         * Resolves to each prompt's best, without its stop token. 1 (the default) draws, or takes
         * the best token. With more, `temperature`, `topK`, `topP`, `seed` and `onToken` are
         * refused, since nothing is drawn and a beam's tokens are known only at the end.
         */
        beams?: number;
        /**
         * Of beam search: a finished sequence's score is its sum of log-probabilities over its
         * length (the tokens written) to this power, as transformers' `length_penalty`: above 0
         * longer sequences are favored, below 0 shorter ones. Default: 1.
         */
        lengthPenalty?: number;
        /**
         * Of beam search, as transformers' `early_stopping`: when it ends before `length`. false
         * (the default): once the best running beam, at its length so far, cannot beat the worst
         * finished; true: once each prompt has `beams` finished sequences; "never": once it
         * cannot beat them at the length that favors it most (the longest it could reach, where
         * `lengthPenalty` is above 0).
         */
        earlyStopping?: boolean | "never";
        /** A token, or several, that ends a sequence; it is not part of what is written. */
        stop?: number | number[];
        /**
         * What the model's first output gives: "logits" (the default), or "probabilities", whose
         * logarithms are taken (a model whose last layer is a softmax).
         */
        scores?: "logits" | "probabilities";
        /**
         * Called with each token as it is written, and its index from 0; awaited. With several
         * prompts, with one token per prompt, null for those that have ended.
         */
        onToken?: (written: Written, index: number) => void | Promise<void>;
        /**
         * "average": every step reads the running average of each weight that an optimizer with
         * `ema` trains, in the weight's place, as `predict` does with `{ weights: "average" }`.
         * Default: "declared".
         */
        weights?: "declared" | "average";
        /**
         * Of a model created with `generation: { input }`: the held inputs, one entry per model
         * input in the model's order, and null in the place of the input written, as
         * `Model.predict` takes a list (null too for an input that the outputs do not depend
         * on): a tensor [batch, ...], or the values of one sequence as an array (with one
         * prompt), or one array per prompt.
         */
        inputs?: HeldInputs;
    }

    /** The held inputs of a model that writes one of several (`GenerateOptions.inputs`). */
    export type HeldInputs = (data.Tensor | ArrayLike<number> | ArrayLike<number>[] | null)[];

    /**
     * What `Model.decoder` gives: the model's decoding pass, step by step, with the states it
     * keeps. Its calls run in the model's order of calls.
     */
    export interface Decoder {
        /** The steps fed since the start or `reset`; once the context is full, those it kept. */
        readonly position: number;
        /**
         * Feeds steps of the model input at the next positions: a tensor [batch, steps, ...], or
         * for a model of tokens an array of them (one sequence) or arrays of one length (several).
         * Resolves to the model outputs after the last step, without the steps dimension, on the
         * host: a tensor where the model has one output ([batch, tokens] for one of scores), else
         * one per output. The caller frees them. The batch stays as first fed, until `reset`.
         * Several steps at the start run as one inference pass where the model allows; once the
         * context is full, it starts again from the last half of what it was fed. With the first
         * steps (after `reset`), `options.inputs` are the held inputs of a model created with
         * `generation: { input }`, as `GenerateOptions.inputs`; they are held until `reset`.
         */
        feed(steps: data.Tensor | ArrayLike<number> | ArrayLike<number>[], options?: { inputs?: HeldInputs }): Promise<data.Tensor | data.Tensor[]>;
        /**
         * Moves the rows of what it keeps, for a search of one's own that follows several
         * candidates (beam search): row i of the states from then on is row `rows[i]` of what
         * they were, and so of the held inputs and of the steps a full context starts again from.
         * Rows may repeat and be left out, and the batch becomes `rows.length`: the next feed
         * gives as many sequences. On a GPU the states move there. A `RangeError` for rows that
         * are not integers from 0 to the batch less one; a `TypeError` where a model in sections
         * keeps states on another instance (a section on a "remote" resource).
         */
        reorder(rows: ArrayLike<number>): Promise<void>;
        /** Forgets what was fed, and the held inputs: the next step is at position 0. */
        reset(): Promise<void>;
        /** Frees the states it keeps. */
        dispose(): Promise<void>;
    }

    /**
     * A model that only predicts: `create` without `losses`, for a network that is built in code
     * and filled with weights from elsewhere (`importWeights`, `setWeights`), or that shares its
     * layers' names with a trained model (a decoder alone). It has no targets, losses, metrics or
     * optimizer, and no training step is built for it: `predict`, `generate`, `export`, and the
     * weights' methods work; `fit` and `evaluate` say that it has no losses. Its file imports as
     * it was, or with `losses` and an `optimizer` as a model that trains.
     */
    export type PredictingModelOptions = Omit<ModelOptions, "losses" | "metrics" | "lossWeights" | "optimizer" | "sampleWeights">;

    export function create(options: ModelOptions): Promise<Model>;
    /** A model that trains in phases (`PhasedModelOptions`). */
    export function create(options: PhasedModelOptions): Promise<Model>;
    /** A model without losses, which only predicts (`PredictingModelOptions`). */
    export function create(options: PredictingModelOptions): Promise<Model>;

    /**
     * Imports a model, called as `gw.model.import()` (`import` is a reserved word, so it is
     * declared under another name), from a file of its format, told from its first bytes:
     * - one saved with `Model.export` (`model.gw`): it trains as the saved model did, and a
     *   checkpoint resumes where it stopped.
     * - an ONNX file (`model.onnx`, opsets 11 to 23), whose graph becomes the model's: what it
     *   computes, on every backend, with its initializers as weights that `fit` fine-tunes
     *   (named from theirs, `layer1.0.conv1.weight` as `layer1.0.conv1/weight`). Its inputs keep
     *   the file's names and layout (an image channels first, where the file has it so), the
     *   batch first whatever size the file fixed; their other named dimensions need `shapes`.
     *   Its outputs are the file's, or those `outputs` names.
     *   `Dropout` drops in training at the file's ratio. A model exported to ONNX here comes
     *   back predicting the same, bit for bit on the CPU, but where the export wrote an op as a
     *   formula (expm1, log1p). An op the import does not read is refused, every such op of the
     *   file listed with its node.
     * - a Keras 3 file (`model.keras`), whose layers are made as GradWeaver's from its
     *   configuration (Functional and Sequential models, nested ones, shared layers; the dense,
     *   convolution, pooling, normalization, dropout, activation, recurrent, attention,
     *   embedding, merging, reshaping and resizing layers), its weights read into them. A layer
     *   or an option not read is refused, every one of the model listed. A legacy Keras `.h5`
     *   (its configuration in its attributes) is read so too. The model trains with the file's
     *   compile settings (losses, metrics, loss weights, optimizer) unless `losses` are given,
     *   and goes on with Adam's (or AdamW's) state and step where the file holds them. A
     *   cross-entropy on probabilities (Keras's default, `from_logits` false) on an output that
     *   ends in softmax or sigmoid sees the scores before it: that output gives the scores in
     *   training and evaluation, and `predict()` the probabilities, as Keras does.
     * - TensorFlow.js's layers format (`model.json`, its shards through `files`), as a Keras
     *   model is: its configuration as our layers, in either shape TensorFlow.js writes;
     *   quantized weights read as float32
     * The file is checked before anything is allocated for it; a damaged one is refused with a
     * message that says what is wrong. A file that holds no losses (a model made to run, not to
     * train, as an ONNX file is) gives a model that predicts, exports and generates, and whose
     * `fit` and `evaluate` say it needs `losses`: imported with them, it trains.
     */
    function importModel(source: ModelSource, options?: ImportOptions): Promise<Model>;
    export { importModel as import };
}
