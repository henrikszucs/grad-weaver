// Generation in sections (sections.js): the states that each layer of the decoding pass leaves
// (attention's keys and values, a recurrent layer's states) stay on the section that holds it
// between tokens. So do the values held through the pass (an encoder's, model/build/held.js), made
// once per sequence, where the one section that reads them made them; others come to the host, and
// each step feeds them from there. The generator (model/generation/stepper.js) is given an empty
// tensor for each value that stays, which, fed back, stands for it there: a state is freed once a
// step has taken it, and either once the generator frees its stand-in (a value held that another
// replaces, states dropped untaken), each value by its own stand-in, so that decoders of one model
// may take turns; what is left, with the model. reorder() moves the rows of what stays where it is
// (decoder.reorder(), beam search).

import { Tensor } from "../../../core/tensor/index.js";

// The generator's stand-in for a value that stays: an empty tensor whose dispose() frees the value
// too, where no step took it.
class StandIn extends Tensor {
    #free;

    constructor(free) {
        super(new Float32Array(0), [0]);
        this.#free = free;
    }

    dispose() {
        super.dispose();
        this.#free();
    }
}

/**
 * Whether the value held `value`, which the step `name` of `steps` gives for the graph input
 * `input`, is made on the one section whose stages of a decoding step read it.
 */
function readWhereMade(steps, name, input, value) {
    const made = steps[name].levels.flat().find((stage) => stage.gives.includes(value))?.section;
    const readers = new Set(steps.decode.levels.flat().filter((stage) => stage.batch.includes(input)).map((stage) => stage.section));
    return made !== undefined && readers.size === 1 && readers.has(made);
}

export class KeptValues {
    #decoding;
    // The generator's stand-in tensor -> { section, kept }, and those not yet freed.
    #kept = new WeakMap();
    #live = new Set();

    /** For a model's decoding part (model/build/decoding.js). */
    constructor(decoding) {
        this.#decoding = decoding;
    }

    /**
     * Runs the step `name` ("decode", "prefill" or "held") of `steps` (sections.js's: per step its
     * levels and fetches) on `feeds`, with `run({ keep, held })`, sections.js's run of it: `keep` the
     * results that stay where they are made, `held` what stayed that it is fed (input name ->
     * { section, kept }). Resolves to the step's results: the model outputs on the host, then the
     * states and the values held, each a stand-in where it stays, else on the host.
     */
    async step(name, feeds, steps, run) {
        const { outputs, states, held } = this.#decoding;
        const heldValues = held?.values ?? [];
        const taken = (inputs) => new Map(inputs.map((input) => [input, this.#kept.get(feeds[input])]).filter(([, value]) => value !== undefined));
        const takenStates = taken(states.map(({ input }) => input));
        const takenHeld = taken(heldValues.map(({ input }) => input));
        // What the step gives after the model outputs: the states (but "held"), then the values held
        // (but "decode"). A state stays on its layer's section, which reads it.
        const count = name === "held" ? 0 : outputs.length;
        const given = [
            ...(name === "held" ? [] : states.map(({ input }) => ({ input, "isHeld": false }))),
            ...(name === "decode" ? [] : heldValues.map(({ input }) => ({ input, "isHeld": true })))
        ];
        const { fetches } = steps[name];
        const keep = new Set();
        given.forEach(({ input, isHeld }, index) => {
            const value = fetches[count + index];
            if (!isHeld || readWhereMade(steps, name, input, value)) {
                keep.add(value);
            }
        });
        let results;
        try {
            results = await run({ keep, "held": new Map([...takenStates, ...takenHeld]) });
        } finally {
            takenStates.forEach((state) => this.#forget(state));
        }
        return results.map((result, index) => (index < count || !keep.has(fetches[index]) ? result : this.#standIn(result)));
    }

    /**
     * `tensors` that the generator holds (states, values held), with their rows moved by
     * `gather(tensors)` (generation/rows.js's reorderRows() of the rows, which frees what it is
     * given): a stand-in keeps standing for its value, which is gathered on its section; another
     * tensor is given back gathered. A value that stays on another instance cannot be moved.
     */
    async reorder(tensors, gather) {
        const staying = tensors.map((tensor) => this.#kept.get(tensor));
        if (staying.some((value) => value !== undefined && !(value.kept instanceof Tensor))) {
            throw new TypeError("reorder() cannot move the rows of states that stay on another instance (a section on a \"remote\" resource).");
        }
        const given = tensors.filter((_, index) => staying[index] === undefined);
        const moved = (await gather([...given, ...staying.filter((value) => value !== undefined).map((value) => value.kept)])).values();
        const results = tensors.map((tensor, index) => (staying[index] === undefined ? moved.next().value : tensor));
        staying.filter((value) => value !== undefined).forEach((value) => {
            value.kept = moved.next().value;
        });
        return results;
    }

    // Frees what stays and was not freed (the model's dispose()).
    dispose() {
        this.#live.forEach((value) => this.#forget(value));
    }

    // The stand-in of `result` ({ section, kept }).
    #standIn(result) {
        const standIn = new StandIn(() => this.#forget(result));
        this.#kept.set(standIn, result);
        this.#live.add(result);
        return standIn;
    }

    // Frees what stayed, once.
    #forget(value) {
        if (value !== undefined && !value.freed) {
            value.freed = true;
            this.#live.delete(value);
            value.kept.dispose();
        }
    }
}
