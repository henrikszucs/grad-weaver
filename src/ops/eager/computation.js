// gw.ops.Computation: a function of the op builder, compiled for each signature that it runs with
// and kept, run on tensors where they are, a GPU's memory included (docs/plans/done/2026-12-28-eager-ops.md);
// with `models`, it runs those models too, with ops.predict(), where their weights are, each run in
// their call queues (models.js; docs/plans/done/2026-12-30-models-in-computations.md), and trains them
// with ops.update(), a run that updates a model one of its training steps
// (docs/plans/done/2026-12-30-training-loops-over-models.md).

import { defaultResource } from "../../backend/registry.js";
import { getResource } from "../../backend/resources.js";
import { requireOptions } from "../../core/options.js";
import { Tensor } from "../../core/tensor/index.js";
import { StepCache } from "./cache.js";
import { inTurns, requireModels, resourceOfModels, sidesOf, storesOf } from "./models.js";
import { describeArgument, onGpu, placeOf, signatureKey } from "./signature.js";
import { makeStep, runStep } from "./step.js";

const OPTIONS = ["call", "resource", "fallback", "signatures", "models"];
// A number given to run() is a scalar of "float32".
const float = () => "float32";

// A Computation dropped without dispose() lets go of its steps once it is collected.
const finalizer = new FinalizationRegistry((steps) => steps.close());

/** Internal: a Computation's kept steps (cache.js), for the tests. */
export const STEPS = Symbol("gradweaver.computation.steps");

/**
 * Checks `fallback`, as compile's ("error" or "resource:<id>"), for `what`: the id of the resource
 * it names, or null.
 */
export function fallbackOption(fallback, what) {
    if (fallback !== "error" && !(typeof fallback === "string" && fallback.startsWith("resource:"))) {
        throw new TypeError(`"fallback" of ${what} must be "error" or "resource:<id>", with the id of a resource.`);
    }
    return fallback === "error" ? null : fallback.slice("resource:".length);
}

/**
 * The Executable's `fallback` for a step on `resource` with the fallback resource `id` (or null):
 * { resource, backend, device }, or null where there is none, or where the step runs on the host,
 * whose backend has a kernel for every op, or on the fallback itself.
 */
export function fallbackOn(id, resource) {
    if (id === null || id === resource || !onGpu(resource)) {
        return null;
    }
    const target = getResource(id);
    if (target.backend === "remote") {
        throw new TypeError(`The fallback, resource "${id}", is another instance's ("remote"): a fallback runs on a resource of this one.`);
    }
    return { "resource": id, "backend": target.backend, "device": target.device };
}

/**
 * The values of the inputs that a step's model ops made (`feeds`, record.js), by name: a model's count
 * of training steps where its pass draws random numbers, as predict() and fit() feed it (the count
 * that its update runs at, where the run updates it: `counted`, place -> countStep()'s); the
 * learning rate of its update.
 */
function feedsOf(feeds, counted) {
    return Object.fromEntries(feeds.map(({ name, side, place, kind }) => {
        const count = counted.get(place);
        if (kind === "rate") {
            return [name, new Tensor([count.learningRate], [], { "dtype": "float64" })];
        }
        return [name, new Tensor([(count?.step ?? side.randomStep()) % 2 ** 32], [], { "dtype": "uint32" })];
    }));
}

export class Computation {
    #call;
    #resource;
    #fallback;
    #steps;
    // The sides of its models (models.js), and what stops each one's telling it of its disposal.
    #models;
    #unlisten;
    #disposed = false;

    /**
     * - call(ops, ...inputs): emits the computation with the op builder, as a layer's call() does,
     *   given a symbolic tensor per input of run(), and returns a value or an array of values; its
     *   builder also takes gradients with ops.gradients(target, sources) (gradients.js)
     * - resource: where it runs; tensors on the host are moved there. Default: where its tensors
     *   are, or the default CPU resource for tensors on the host
     * - fallback: "error" (default; with models, the first one's compile.fallback) or
     *   "resource:<id>", as compile's
     * - signatures: the most steps kept, one per signature (default 16)
     * - models: the models that call() runs with ops.predict(); it then runs on their resource
     */
    constructor(options) {
        requireOptions(options, OPTIONS, "The options of a Computation");
        const { call, resource, fallback, signatures = 16, models } = options;
        if (typeof call !== "function") {
            throw new TypeError("A Computation needs \"call\": a function of the op builder and its inputs, (ops, ...inputs) => a value or an array of values, written as a layer's call() is.");
        }
        if (resource !== undefined) {
            if (typeof resource !== "string") {
                throw new TypeError("\"resource\" of a Computation must be the id of a resource.");
            }
            if (getResource(resource).backend === "remote") {
                throw new TypeError(`A Computation cannot run on resource "${resource}": it is another instance's ("remote"), which holds no tensors.`);
            }
        }
        if (!Number.isInteger(signatures) || signatures < 1) {
            throw new RangeError(`"signatures" of a Computation must be a positive integer, the most steps it keeps, but got ${signatures}.`);
        }
        this.#call = call;
        this.#resource = resource;
        this.#fallback = fallback === undefined ? undefined : fallbackOption(fallback, "a Computation");
        this.#models = sidesOf(models);
        const steps = new StepCache(signatures);
        this.#steps = steps;
        // A model disposed takes the steps that run it along (not this Computation, which the
        // model's queue would otherwise keep).
        this.#unlisten = this.#models.map((side) => side.onDisposed(() => steps.clear()));
        finalizer.register(this, steps, this);
    }

    get [STEPS]() {
        return this.#steps;
    }

    /**
     * Runs the computation on `inputs`, an array of tensors and numbers (scalars of "float32";
     * a tensor of shape [] gives another dtype). Resolves to what call() gives, as tensors: on the
     * GPU resource it runs on, or on the host. Each new signature (the inputs' shapes and dtypes,
     * and the resource) compiles a step; numbers that change from run to run compile nothing.
     */
    async run(inputs) {
        if (this.#disposed) {
            throw new Error("This Computation is disposed.");
        }
        if (!Array.isArray(inputs)) {
            throw new TypeError("run() takes a Computation's inputs as an array of tensors and numbers: run([x, 0.5]).");
        }
        inputs.forEach((input, position) => {
            if (!(input instanceof Tensor) && typeof input !== "number") {
                throw new TypeError(`run(): input ${position} is ${describeArgument(input)}, but a Computation's inputs are tensors (gw.data.Tensor) and numbers.`);
            }
        });
        if (this.#models.length > 0) {
            requireModels(this.#models);
            // A run that writes the models' variables takes their turns alone, as fit() does.
            const { writes } = this.#modelStep(inputs);
            return inTurns(this.#models, () => this.#runModels(inputs), writes);
        }
        const { "resource": placed, onDevice } = placeOf(inputs, this.#resource, onGpu, "This Computation");
        const resource = placed ?? await defaultResource();
        return runStep(this.#stepFor(inputs, resource, onDevice, this.#fallback ?? null), inputs);
    }

    // The step of a run with models, on their resource: where their weights are now.
    #modelStep(inputs) {
        const resource = resourceOfModels(this.#models, this.#resource);
        const { onDevice } = placeOf(inputs, resource, onGpu, "This Computation");
        const fallback = this.#fallback !== undefined ? this.#fallback : this.#models.map((side) => side.fallback()).find((id) => id !== null) ?? null;
        return this.#stepFor(inputs, resource, onDevice, fallback);
    }

    // A run with models, in their turn: on their resource, reading and writing their weights where
    // they are. Each model that it updates counts it as one of its training steps, taken back where
    // it fails.
    async #runModels(inputs) {
        const step = this.#modelStep(inputs);
        const read = await storesOf(step.reads);
        const counted = new Map(step.updates.map((place) => [place, this.#models[place].countStep()]));
        let fed = {};
        try {
            fed = feedsOf(step.feeds, counted);
            return await runStep(step, inputs, { "variables": read.store, fed });
        } catch (error) {
            counted.forEach((count) => count.undo());
            throw error;
        } finally {
            read.dispose();
            Object.values(fed).forEach((tensor) => tensor.dispose());
        }
    }

    // The step of a signature, made and kept where none is.
    #stepFor(inputs, resource, onDevice, fallback) {
        const key = signatureKey(resource, "", inputs, onDevice, float);
        let step = this.#steps.get(key);
        if (step === undefined) {
            step = makeStep((ops, symbolic) => this.#call(ops, ...symbolic), inputs, { resource, onDevice, "numberDType": float, "fallback": fallbackOn(fallback, resource), "what": "A Computation's call()", "models": this.#models });
            this.#steps.set(key, step);
        }
        return step;
    }

    /** Frees the steps it keeps. Safe to call more than once. */
    dispose() {
        if (!this.#disposed) {
            this.#disposed = true;
            this.#unlisten.forEach((stop) => stop());
            this.#steps.close();
            finalizer.unregister(this);
        }
    }

    [Symbol.dispose]() {
        this.dispose();
    }
}
