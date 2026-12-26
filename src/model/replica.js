// One resource of a model (runner.js): its device, the model's variables there, and the steps
// compiled for it. A model on one resource has one replica; on several (data parallelism,
// parallel.js), one per resource, the first of which, the primary, holds the weights that count:
// it alone runs the update and predictions, and gives the others the weights.

import { getResource } from "../backend/registry.js";
import { DeviceVariableStore, MemoryVariableStore, VariableStore } from "../core/runtime/variables/index.js";
import { Tensor } from "../core/tensor/index.js";
import { ResourceLostError } from "../errors.js";
import { RANDOM_STEP } from "./build/index.js";
import { compileSteps } from "./compile.js";

/**
 * The feeds of a step (or undefined, for a step on no batch), with the graph input RANDOM_STEP
 * fed `randomStep` where the step is on a batch and the graph draws random numbers (Dropout):
 * { feeds, step }, where `step` is the tensor made for it, for the caller to free, or null.
 */
export function withRandomStep(graph, feeds, randomStep) {
    if (feeds === undefined || Object.keys(feeds).length === 0 || !graph.inputs.has(RANDOM_STEP)) {
        return { feeds, "step": null };
    }
    const step = new Tensor([randomStep % 2 ** 32], [], { "dtype": "uint32" });
    return { "feeds": { ...feeds, [RANDOM_STEP]: step }, step };
}

// The steps of a model on one resource, of the primary of several, and of the others.
export const STEPS = {
    "single": ["train", "apply", "evaluate", "evaluateMaster", "predict", "predictMaster", "metrics", "decode", "prefill", "held"],
    "primary": ["gradients", "update", "reset", "apply", "divisors", "evaluate", "evaluateMaster", "predict", "predictMaster", "metrics", "decode", "prefill", "held"],
    "other": ["gradients", "evaluate", "evaluateMaster"],
    // Of the others where each one free takes the next job (distribution: "replicas").
    "equal": ["gradients", "evaluate", "evaluateMaster", "predict", "predictMaster"]
};

/**
 * The variable store of a graph on a device: of every variable, or of those named in `names`. On a
 * GPU, weights and optimizer state stay in the device's memory between steps; on "wasm", in its
 * WebAssembly memory.
 */
export function storeFor(graph, device, names = undefined) {
    if (device.hostMemory === false) {
        return new DeviceVariableStore(graph, device, names);
    }
    return device.holdsVariables ? new MemoryVariableStore(graph, device) : new VariableStore(graph);
}

export class Replica {
    #built;
    // The resource's id, and its device as it was when the model was created.
    resource;
    device;
    variables;
    // Step name -> Executable.
    #steps;

    /**
     * Compiles the steps `names` (see STEPS) of `built` on `resource`, which throws a
     * CompileError if one cannot be compiled, and makes the variable store: of every variable, or
     * of those named in `variables`.
     */
    constructor(built, resource, compile, names, variables = undefined) {
        this.#built = built;
        this.resource = resource;
        const { backend, device } = getResource(resource);
        this.device = device;
        this.variables = storeFor(built.graph, device, variables);
        try {
            this.#steps = compileSteps(built, { resource, backend, device }, compile, names);
        } catch (error) {
            this.variables.dispose();
            throw error;
        }
    }

    // True if the device has memory of its own (a GPU), whose steps run asynchronously.
    get onDevice() {
        return this.device.hostMemory === false;
    }

    // What the compiler noted about every step (see core/compiler/diagnostics.js).
    get notes() {
        return Object.values(this.#steps).flatMap((step) => step.notes);
    }

    // True if the step `name` was compiled here.
    has(name) {
        return Object.hasOwn(this.#steps, name);
    }

    // The plan of the step `name` for a batch size.
    plan(name, batch) {
        return this.#steps[name].plan(batch);
    }

    // Fails once the resource was removed or lost: its memory went with it. The error says which,
    // where the device tells why (its `reason`).
    requireResource() {
        if (this.device.alive === false) {
            throw new ResourceLostError(this.resource, this.device.reason ?? "it was removed");
        }
    }

    /**
     * Runs the step `name` with { feeds, variables }. Where the step is fed (a step on a batch)
     * and the graph draws random numbers (Dropout), `randomStep` is fed to them. Resolves to the
     * step's results. Checked before every step: the resource can be removed from a callback of
     * fit(), and its memory goes with it.
     */
    async run(name, options, randomStep) {
        this.requireResource();
        const { feeds, step } = withRandomStep(this.#built.graph, options.feeds, randomStep);
        try {
            return await this.#steps[name].run({ ...options, feeds });
        } finally {
            step?.dispose();
        }
    }

    // Frees the compiled steps and the variables. The replica cannot be used afterwards.
    dispose() {
        Object.values(this.#steps).forEach((step) => step.dispose());
        this.variables.dispose();
        this.variables = null;
    }
}
