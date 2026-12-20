// The batches of the zoo's language models (modelTest()'s data), from a text and its tokenizer:
// windows of a text's tokens, each with the same moved by one as its classes (each step's next
// token), as a language model trains; and a prompt to write after.

/**
 * `count` windows of `steps` tokens of `ids` (an Int32Array) from token `start` on, one after
 * another: { x, y } of { values, shape: [count, steps] }, y each window's next tokens.
 */
export function tokenWindows(ids, start, count, steps) {
    const x = new Int32Array(count * steps);
    const y = new Int32Array(count * steps);
    for (let window = 0; window < count; window++) {
        const at = start + window * steps;
        x.set(ids.subarray(at, at + steps), window * steps);
        y.set(ids.subarray(at + 1, at + steps + 1), window * steps);
    }
    return { "x": { "values": x, "shape": [count, steps] }, "y": { "values": y, "shape": [count, steps] } };
}

/**
 * The batches from the first `characters` of `text`, tokenized by `encode` (text -> ids): predict,
 * two windows of `steps` from their end; step, `batch` windows from their start; run, `run`
 * batches of windows after those; generate, the prompt's tokens [1, length].
 */
export function languageBatches(encode, text, { steps, batch, run, prompt, characters = 30000 }) {
    const ids = Int32Array.from(encode(text.slice(0, characters)));
    const written = Int32Array.from(encode(prompt));
    return {
        "predict": { "x": tokenWindows(ids, ids.length - 2 * steps - 1, 2, steps).x },
        "step": tokenWindows(ids, 0, batch, steps),
        "run": tokenWindows(ids, batch * steps, batch * run, steps),
        "generate": { "x": { "values": written, "shape": [1, written.length] } }
    };
}
