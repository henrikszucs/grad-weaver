// Beam search (step 4 of docs/plans/done/2026-12-30-beam-search.md): generate() with `beams` writes what
// transformers 5.27.1's beam search writes without sampling (`_beam_search`). A prompt runs once,
// and its states are copied to its beams (the Stepper's reorder()). After each step, where the
// scores are, a Computation takes each row's log-probabilities plus its running score and their
// best (topK), so that the scores are not read; the host merges a prompt's beams' candidates into
// its K best, which torch.topk over beams × tokens takes, and keeps transformers' books
// (books.js). The rows of the running beams are then moved, and their tokens fed.

import { Tensor } from "../../core/tensor/index.js";
import { Computation } from "../../ops/eager/computation.js";
import { advance, booksOf, goesOn, NONE } from "./books.js";

// The Computation of a step's candidates: each row's log-probabilities in float32 (the logarithm
// of probabilities), plus the row's running score, and the k best of the row with their tokens.
const candidatesOf = (k, probabilities) => () => new Computation({
    "call": (ops, scores, running) => {
        const wide = ops.cast(scores, "float32");
        const sums = ops.add(probabilities ? ops.log(wide) : ops.logSoftmax(wide, -1), running);
        return [ops.topK(sums, k), ops.argTopK(sums, k)];
    }
});

/**
 * The K best candidates of each prompt after a step, { value, beam, token }, in torch.topk's
 * order over beams × tokens: by value, then by place. `scores` [rows, 1, tokens] where the step
 * left them (freed); `running` the rows' running scores, float32s.
 */
async function candidates(scores, running, { count, beams, probabilities, generation }) {
    const rows = running.length;
    // A row's best `count` hold every candidate of it among the prompt's best `count`.
    const k = Math.min(count, scores.shape[2]);
    let results;
    try {
        const host = new Tensor(Float32Array.from(running), [rows, 1, 1]);
        const fed = scores.resource === "host" ? host : await host.to(scores.resource).finally(() => host.dispose());
        try {
            results = await generation.kept(`generation.beams:${k}:${probabilities}`, candidatesOf(k, probabilities)).run([scores, fed]);
        } finally {
            fed.dispose();
        }
    } finally {
        scores.dispose();
    }
    const [values, tokens] = await Promise.all(results.map((tensor) => tensor.data())).finally(() => results.forEach((tensor) => tensor.dispose()));
    return Array.from({ "length": rows / beams }, (_, prompt) => {
        const all = [];
        for (let row = prompt * beams; row < (prompt + 1) * beams; row++) {
            // A NaN comes first in topK's order, and is everywhere in a row after logSoftmax.
            if (Number.isNaN(values[row * k])) {
                throw new RangeError(`generate(): the model's scores after prompt ${prompt} hold NaN${probabilities ? " (a probability below 0, or NaN)" : ""}.`);
            }
            for (let at = row * k; at < (row + 1) * k; at++) {
                all.push({ "value": values[at], "beam": row - prompt * beams, "token": tokens[at] });
            }
        }
        return all.sort((a, b) => b.value - a.value || a.beam - b.beam || a.token - b.token).slice(0, count);
    });
}

/** The options of beam search, checked: what is drawn has no place in it. */
function searchOptions(options) {
    for (const name of ["temperature", "topK", "topP", "seed"]) {
        if (options[name] !== undefined) {
            throw new TypeError(`generate(): beam search draws nothing, so "${name}" has no place beside "beams".`);
        }
    }
    if (options.onToken !== undefined) {
        throw new TypeError("generate(): a beam's tokens are known only once the search ends, so \"onToken\" has no place beside \"beams\".");
    }
    const { scores = "logits", lengthPenalty = 1, earlyStopping = false } = options;
    if (scores !== "logits" && scores !== "probabilities") {
        throw new TypeError("generate(): \"scores\" must be \"logits\" or \"probabilities\".");
    }
    return { "probabilities": scores === "probabilities", lengthPenalty, earlyStopping };
}

/**
 * Beam search with `stepper` (fed from its start) and `generation` (the runner's part for it,
 * runner-generation.js) after `sequences` (the prompts, of one length), with generate()'s
 * `options` checked there (`length`, `beams`, `stops`). Resolves to each prompt's best finished
 * sequence, without its stop token.
 */
export async function beamSearch(stepper, generation, sequences, options) {
    const { length, beams, stops, inputs } = options;
    const { probabilities, lengthPenalty, earlyStopping } = searchOptions(options);
    const settings = { beams, stops, length, lengthPenalty, earlyStopping };
    // transformers keeps (1 + its end tokens, at least 2) × beams candidates a step, so that
    // `beams` of them go on where the best end.
    const count = Math.max(2, 1 + stops.size) * beams;
    const books = booksOf(sequences.length, beams);
    stepper.reset();
    const outputs = await stepper.feed(sequences.flat(), sequences[0].length, inputs, "generate()", false);
    outputs.slice(1).forEach((output) => output.dispose());
    if (outputs[0].shape.length !== 3) {
        outputs[0].dispose();
        throw new TypeError(`generate() needs scores of the tokens: the model's first output must be [batch, steps, tokens], but a step of it is [${outputs[0].shape.slice(2).join(", ")}].`);
    }
    // The prompt's rows copied to its beams, the first of which alone starts with a score of 0.
    const copies = sequences.flatMap((_, prompt) => new Array(beams).fill(prompt));
    await stepper.reorder(copies, "generate()");
    let [scores] = await generation.reorder(outputs.slice(0, 1), copies);
    let running = copies.map((_, row) => (row % beams === 0 ? 0 : NONE));
    for (let generated = 0; ; generated++) {
        const picks = await candidates(scores, running, { count, beams, probabilities, generation });
        const hits = books.map((book, prompt) => advance(book, picks[prompt], { ...settings, generated }));
        if (!goesOn(books, hits, earlyStopping)) {
            break;
        }
        running = books.flatMap((book) => book.running.map(({ score }) => score));
        await stepper.reorder(books.flatMap((book, prompt) => book.running.map(({ beam }) => prompt * beams + beam)), "generate()");
        const fed = await stepper.feed(books.flatMap((book) => book.running.map(({ tokens }) => tokens.at(-1))), 1, undefined, "generate()", false);
        fed.slice(1).forEach((output) => output.dispose());
        [scores] = fed;
    }
    return books.map(({ finished }) => {
        const { tokens } = finished[0];
        const end = tokens.findIndex((token) => stops.has(token));
        return end === -1 ? tokens : tokens.slice(0, end);
    });
}
