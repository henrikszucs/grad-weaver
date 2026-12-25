// What a model that generates (built with `generation: true`, model/build/decoding.js) runs token by
// token: a Stepper feeds steps of the model input at the next position, with the states the steps
// before left (the key-value caches, a recurrent layer's states), and gives the scores after the
// last. A prompt of several steps runs as one inference pass where the model has that step
// ("prefill"). Once the context is full, it starts again from the last half of what it was fed.
// Not queued: the public Decoder (decoder.js) and generate() (generate.js) run it inside the
// model's calls.

import { BATCH } from "../../core/graph/batch.js";
import { sizeOf } from "../../core/graph/shape.js";
import { Tensor } from "../../core/tensor/index.js";
import { modelInputOf } from "../build/index.js";

// The shape of a graph input with the batch dimension `batch`.
const shapeOf = (input, batch) => input.shape.map((dimension) => (dimension === BATCH ? batch : dimension));

export class Stepper {
    #built;
    #runner;
    // The graph input of the model input: [batch, context, ...step].
    #modelInput;
    // The steps of the context, and the values of one step of one sequence.
    #context;
    #stepSize;
    // The batch size, once something is fed; the steps fed; and where the model has a context
    // (`decoding.window`), each fed step's values, [batch, ...step], in order: what a full
    // context starts again from.
    #batch = null;
    #position = 0;
    #history = [];
    // The states the last step left (tensors, on the GPU of a model there), null before the first.
    #states = null;

    /** For a model's built parts and its runner (runner.js). */
    constructor(built, runner) {
        if (!built.decoding) {
            throw new Error("This model does not generate: create it with { generation: true }. A model loaded from a file generates where the saved one did.");
        }
        this.#built = built;
        this.#runner = runner;
        // The model input that the decoding pass steps through: the one, or of a model with phases
        // the one its outputs depend on (build/decoding.js).
        this.#modelInput = built.graph.inputs.get(modelInputOf(built.decoding));
        [, this.#context] = this.#modelInput.shape;
        this.#stepSize = sizeOf(this.#modelInput.shape.slice(2));
    }

    // Steps fed so far, since the start or the last reset (after a full context, those kept).
    get position() {
        return this.#position;
    }

    // The batch size, or null before the first feed.
    get batch() {
        return this.#batch;
    }

    // The shape of one step of the model input, and its dtype.
    get step() {
        return { "shape": this.#modelInput.shape.slice(2), "dtype": this.#modelInput.dtype };
    }

    /**
     * Feeds `values` (a typed array or an array of numbers, [batch, steps, ...step] in order) of
     * `steps` steps. Resolves to the model outputs after the last, each read to the host:
     * { data, shape }, without the steps dimension.
     */
    async feed(values, steps) {
        const width = values.length / steps;
        const batch = width / this.#stepSize;
        if (!Number.isInteger(batch) || batch < 1) {
            throw new RangeError(`A step of the model input holds ${this.#stepSize} value(s) per sequence, but ${values.length} values do not make ${steps} step(s) of them.`);
        }
        if (this.#batch !== null && batch !== this.#batch) {
            throw new RangeError(`This decoder was fed ${this.#batch} sequence(s); reset() it to feed ${batch}.`);
        }
        this.#batch = batch;
        // [steps] of [batch, ...step].
        const fed = Array.from({ "length": steps }, (_, index) => {
            const step = new Array(width);
            for (let sequence = 0; sequence < batch; sequence++) {
                for (let at = 0; at < this.#stepSize; at++) {
                    step[sequence * this.#stepSize + at] = values[(sequence * steps + index) * this.#stepSize + at];
                }
            }
            return step;
        });
        return this.#run(fed);
    }

    // Forgets what was fed: the next feed starts at position 0.
    reset() {
        this.#position = 0;
        this.#history = [];
        this.#batch = null;
        this.#dropStates();
    }

    // Frees the states.
    dispose() {
        this.reset();
    }

    // Runs the steps `fed` ([batch, ...step] each), and resolves to the outputs after the last.
    async #run(fed) {
        const { decoding } = this.#built;
        let outputs = null;
        let next = 0;
        if (this.position === 0 && fed.length > 1 && this.#built.prefill) {
            const count = Math.min(fed.length, decoding.window ?? this.#context);
            outputs = await this.#prefill(fed.slice(0, count));
            next = count;
        }
        for (; next < fed.length; next++) {
            if (decoding.window !== null && this.position === decoding.window) {
                await this.#restart();
            }
            outputs = await this.#decode(fed[next]);
        }
        return outputs;
    }

    // Once the context is full: the states again from the last half of the steps fed.
    async #restart() {
        const kept = this.#history.slice(this.#history.length - Math.floor(this.#history.length / 2));
        this.#position = 0;
        this.#history = [];
        this.#dropStates();
        await this.#run(kept);
    }

    // One step at the next position: its outputs, read to the host.
    async #decode(step) {
        const { decoding, graph } = this.#built;
        const batch = this.#batch;
        const feeds = {
            [decoding.input]: new Tensor(step, [batch, 1, ...this.step.shape], { "dtype": this.step.dtype }),
            [decoding.position]: new Tensor([this.position], [], { "dtype": "int32" })
        };
        // Zeros before the first step.
        const made = this.#states === null ? decoding.states.map(({ input }) => {
            const shape = shapeOf(graph.inputs.get(input), batch);
            return new Tensor(new Array(sizeOf(shape)).fill(0), shape, { "dtype": graph.inputs.get(input).dtype });
        }) : [];
        const states = this.#states ?? made;
        decoding.states.forEach(({ input }, index) => {
            feeds[input] = states[index];
        });
        let results;
        try {
            results = await this.#runner.decodeStep("decode", feeds);
        } catch (error) {
            made.forEach((state) => state.dispose());
            throw error;
        } finally {
            feeds[decoding.input].dispose();
            feeds[decoding.position].dispose();
        }
        // The states fed are replaced by those the step left.
        states.forEach((state) => state.dispose());
        this.#took(results.slice(decoding.outputs.length), [step]);
        return readOutputs(results.slice(0, decoding.outputs.length), 0);
    }

    // The first steps at once: the inference pass on them, the context's other steps zeros, whose
    // results the causal layers never look at. Its outputs at the last step, read to the host.
    async #prefill(steps) {
        const built = this.#built;
        const batch = this.#batch;
        const values = new Array(batch * this.#context * this.#stepSize).fill(0);
        steps.forEach((step, index) => {
            for (let sequence = 0; sequence < batch; sequence++) {
                for (let at = 0; at < this.#stepSize; at++) {
                    values[(sequence * this.#context + index) * this.#stepSize + at] = step[sequence * this.#stepSize + at];
                }
            }
        });
        const input = new Tensor(values, shapeOf(this.#modelInput, batch), { "dtype": this.#modelInput.dtype });
        let results;
        try {
            results = await this.#runner.decodeStep("prefill", { [this.#modelInput.node.attrs.name]: input });
        } finally {
            input.dispose();
        }
        const count = built.decoding.outputs.length;
        this.#dropStates();
        this.#took(results.slice(count), steps);
        return readOutputs(results.slice(0, count), steps.length - 1);
    }

    // After a run of `steps`: the states it left.
    #took(states, steps) {
        this.#states = states;
        this.#position += steps.length;
        if (this.#built.decoding.window !== null) {
            this.#history.push(...steps);
        }
    }

    #dropStates() {
        this.#states?.forEach((state) => state.dispose());
        this.#states = null;
    }
}

/**
 * Of tensors [batch, steps, ...rest]: the values at step `at`, read to the host, each
 * { data, shape: [batch, ...rest], dtype }. The tensors are freed.
 */
async function readOutputs(tensors, at) {
    try {
        return await Promise.all(tensors.map(async (tensor) => {
            const [batch, steps, ...rest] = tensor.shape;
            const all = await tensor.data();
            const size = sizeOf(rest);
            const data = new all.constructor(batch * size);
            for (let sequence = 0; sequence < batch; sequence++) {
                data.set(all.subarray((sequence * steps + at) * size, (sequence * steps + at + 1) * size), sequence * size);
            }
            return { data, "shape": [batch, ...rest], "dtype": tensor.dtype };
        }));
    } finally {
        tensors.forEach((tensor) => tensor.dispose());
    }
}
