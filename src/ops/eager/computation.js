// gw.ops.Computation: a function of the op builder, compiled for each signature that it runs with
// and kept, run on tensors where they are, a GPU's memory included (docs/plans/done/2026-12-28-eager-ops.md).

import { defaultResource } from "../../backend/registry.js";
import { getResource } from "../../backend/resources.js";
import { requireOptions } from "../../core/options.js";
import { Tensor } from "../../core/tensor/index.js";
import { StepCache } from "./cache.js";
import { describeArgument, onGpu, placeOf, signatureKey } from "./signature.js";
import { makeStep, runStep } from "./step.js";

const OPTIONS = ["call", "resource", "fallback", "signatures"];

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

export class Computation {
    #call;
    #resource;
    #fallback;
    #steps;
    #disposed = false;

    /**
     * - call(ops, ...inputs): emits the computation with the op builder, as a layer's call() does,
     *   given a symbolic tensor per input of run(), and returns a value or an array of values; its
     *   builder also takes gradients with ops.gradients(target, sources) (gradients.js)
     * - resource: where it runs; tensors on the host are moved there. Default: where its tensors
     *   are, or the default CPU resource for tensors on the host
     * - fallback: "error" (default) or "resource:<id>", as compile's
     * - signatures: the most steps kept, one per signature (default 16)
     */
    constructor(options) {
        requireOptions(options, OPTIONS, "The options of a Computation");
        const { call, resource, fallback = "error", signatures = 16 } = options;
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
        this.#fallback = fallbackOption(fallback, "a Computation");
        this.#steps = new StepCache(signatures);
        finalizer.register(this, this.#steps, this);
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
        const { "resource": placed, onDevice } = placeOf(inputs, this.#resource, onGpu, "This Computation");
        const resource = placed ?? await defaultResource();
        const float = () => "float32";
        const key = signatureKey(resource, "", inputs, onDevice, float);
        let step = this.#steps.get(key);
        if (step === undefined) {
            step = makeStep((ops, symbolic) => this.#call(ops, ...symbolic), inputs, { resource, onDevice, "numberDType": float, "fallback": fallbackOn(this.#fallback, resource), "what": "A Computation's call()" });
            this.#steps.set(key, step);
        }
        return runStep(step, inputs);
    }

    /** Frees the steps it keeps. Safe to call more than once. */
    dispose() {
        if (!this.#disposed) {
            this.#disposed = true;
            this.#steps.close();
            finalizer.unregister(this);
        }
    }

    [Symbol.dispose]() {
        this.dispose();
    }
}
