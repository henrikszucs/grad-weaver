// What a model that generates (built with `generation`, model/build/decoding.js) runs token by
// token: a Stepper feeds steps of the input written at the next position, with the states the steps
// before left (the key-value caches, a recurrent layer's states), and gives the scores after the
// last. A prompt of several steps runs as one inference pass where the model has that step
// ("prefill"). Of a model that writes one of several inputs, the held inputs come with the first
// steps (held.js), and the values held through the decoding pass (an encoder's) are made once per
// sequence: by the prompt's pass, or else by a step of their own ("held"). Once the context is
// full, it starts again from the last half of what it was fed. Not queued: the public Decoder
// (decoder.js) and generate() (generate.js) run it inside the model's calls.

import { sizeOf } from "../../core/graph/shape.js";
import { Tensor } from "../../core/tensor/index.js";
import { modelInputOf } from "../build/index.js";
import { heldInputs } from "./held.js";
import { promptValues, readOutputs, shapeOf, stepsOf, zeroStates } from "./steps.js";

export class Stepper {
    #built;
    #runner;
    // The graph input of the input written: [batch, context, ...step].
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
    // Whether something was fed since the start or the last reset(); of a model that holds inputs,
    // those given with the first steps (tensors on the host by graph input, kept until reset(): a
    // full context starts again from them), and the values held that the "prefill" or "held" step
    // made of them (on the GPU of a model there), null before.
    #started = false;
    #given = null;
    #held = null;

    /** For a model's built parts and its runner (runner.js). */
    constructor(built, runner) {
        if (!built.decoding) {
            throw new Error("This model does not generate: create it with { generation: true }. A model loaded from a file generates where the saved one did.");
        }
        this.#built = built;
        this.#runner = runner;
        // The model input that the decoding pass steps through: the one, the one that `generation`
        // names, or of a model with phases the one its outputs depend on (build/decoding.js).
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

    // The shape of one step of the input written, and its dtype.
    get step() {
        return { "shape": this.#modelInput.shape.slice(2), "dtype": this.#modelInput.dtype };
    }

    /**
     * Feeds `values` (a typed array or an array of numbers, [batch, steps, ...step] in order) of
     * `steps` steps, with the first steps `inputs`, the held inputs of a model that holds some
     * (held.js; `method` names the function in errors). Resolves to the model outputs after the
     * last, each read to the host: { data, shape }, without the steps dimension.
     */
    async feed(values, steps, inputs, method = "feed()") {
        const width = values.length / steps;
        const batch = width / this.#stepSize;
        if (!Number.isInteger(batch) || batch < 1) {
            throw new RangeError(`A step of the model input holds ${this.#stepSize} value(s) per sequence, but ${values.length} values do not make ${steps} step(s) of them.`);
        }
        if (this.#batch !== null && batch !== this.#batch) {
            throw new RangeError(`This decoder was fed ${this.#batch} sequence(s); reset() it to feed ${batch}.`);
        }
        if (!this.#started) {
            this.#given = await heldInputs(this.#built, inputs, batch, method);
            this.#started = true;
        } else if (inputs !== undefined) {
            throw new TypeError(`${method}: the held inputs come with the first steps; reset() the decoder to give others.`);
        }
        this.#batch = batch;
        return this.#run(stepsOf(values, steps, batch, this.#stepSize));
    }

    // Forgets what was fed: the next feed starts at position 0, with held inputs of its own.
    reset() {
        this.#position = 0;
        this.#history = [];
        this.#batch = null;
        this.#started = false;
        this.#dropStates();
        this.#keepHeld(null);
        this.#given?.forEach((tensor) => tensor.dispose());
        this.#given = null;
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
        } else if (this.#held === null && this.#built.held) {
            this.#keepHeld(await this.#runner.decodeStep("held", Object.fromEntries(this.#given)));
        }
        for (; next < fed.length; next++) {
            if (decoding.window !== null && this.position === decoding.window) {
                await this.#restart();
            }
            outputs = await this.#decode(fed[next]);
        }
        return outputs;
    }

    // Once the context is full: the states again from the last half of the steps fed. What is held
    // stays.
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
        // The held inputs too, which a layer of the pass may read as they are.
        const feeds = {
            ...Object.fromEntries(this.#given ?? []),
            [decoding.input]: new Tensor(step, [batch, 1, ...this.step.shape], { "dtype": this.step.dtype }),
            [decoding.position]: new Tensor([this.position], [], { "dtype": "int32" })
        };
        // Zeros before the first step.
        const made = this.#states === null ? zeroStates(decoding, graph, batch) : [];
        const states = this.#states ?? made;
        decoding.states.forEach(({ input }, index) => {
            feeds[input] = states[index];
        });
        decoding.held?.values.forEach(({ input }, index) => {
            feeds[input] = this.#held[index];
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

    // The first steps at once: the inference pass on them (the context's other steps zeros) and on
    // the held inputs. Its outputs at the last step, read to the host.
    async #prefill(steps) {
        const { decoding } = this.#built;
        const batch = this.#batch;
        const input = new Tensor(promptValues(steps, batch, this.#context, this.#stepSize), shapeOf(this.#modelInput, batch), { "dtype": this.#modelInput.dtype });
        let results;
        try {
            results = await this.#runner.decodeStep("prefill", { [this.#modelInput.node.attrs.name]: input, ...Object.fromEntries(this.#given ?? []) });
        } finally {
            input.dispose();
        }
        const count = decoding.outputs.length;
        const states = count + decoding.states.length;
        this.#dropStates();
        this.#took(results.slice(count, states), steps);
        this.#keepHeld(results.slice(states));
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

    // The values held from now on (or null), those before freed.
    #keepHeld(values) {
        this.#held?.forEach((value) => value.dispose());
        this.#held = values;
    }
}
