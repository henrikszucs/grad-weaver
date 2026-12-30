// GPT-2: a language model that OpenAI trained on eight million web pages and published, run
// here with its own weights. The Shakespeare tutorial trains a small Transformer from nothing;
// this one builds the same kind of network at GPT-2 small's size (124 million weights), fills it
// with the published weights, and lets it write. Shows a network built in code to fit a
// published model (model.mjs), weights from a safetensors file as PyTorch saved them
// (importWeights() with PyTorch's layout), GPT-2's tokenizer (text to tokens and back, also
// while the text is being written), the scores of the next token, and generate() with its
// choices: the best token every time, the likeliest of several beams, or drawn with a
// temperature.
//
// Run it:  node examples/nlp/gpt2/main.mjs
//          node examples/nlp/gpt2/main.mjs "A text of your own to continue"
//
// The weights (548 MB) and the tokenizer's files (2.7 MB) come from the repository's datasets/
// folder (see datasets/README.md); what is missing is downloaded, once. Nothing is trained. On a
// GPU a token takes 10 to 20 milliseconds; on the CPU about 120, and the first one several seconds.

import gw from "gradweaver";
import { loadGpt2Tokenizer, loadGpt2Weights as loadWeightsFile } from "../../../datasets/index.mjs";
import { createGpt2, GPT2, loadGpt2Weights } from "./model.mjs";

// "auto" picks the fastest backend this machine has: WebGPU if there is a GPU (in Node, with
// the "webgpu" package installed), the CPU otherwise ("wasm", in WebAssembly).
const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
const onCpu = backend === "wasm" || backend === "js";

// How many tokens the network reads at once: the text so far, and what it writes. GPT-2 was
// trained with 1,024, and a model here has one fixed size. On a GPU that is affordable. On the
// CPU the first token costs a pass over the whole context, however short the text is (40
// seconds at 1,024), and every later one more the longer it is; 256 tokens, some 190 words,
// are enough for what is written here.
const CONTEXT = onCpu ? 256 : GPT2.positions;

// --- The tokenizer ----------------------------------------------------------------------------

// GPT-2 reads tokens: pieces of words, 50,257 of them, found by joining the most frequent
// pairs of bytes of its training text over and over (byte-pair encoding). A common word is one
// token, with the space before it; a rare one is several.
const files = await loadGpt2Tokenizer();
const tokenizer = new gw.data.tokenizers.BytePair({ "vocabulary": files.vocabulary, "merges": files.merges });
const shown = (tokens) => Array.from(tokens, (token) => JSON.stringify(tokenizer.decode([token]))).join(" ");
console.log(`"Tokenizers are unremarkable" as tokens: ${shown(tokenizer.encode("Tokenizers are unremarkable"))}`);

// --- The network and its weights --------------------------------------------------------------

const start = performance.now();
const model = await createGpt2(gw, { "context": CONTEXT, resource });
{
    // The file's bytes, checked against their hash. They are needed only until the weights are
    // in the model (on a GPU, in its memory).
    const { safetensors } = await loadWeightsFile();
    await loadGpt2Weights(gw, model, safetensors);
}
const { parameters, layers } = model.summary();
console.log(`GPT-2 small on "${backend}": ${(parameters / 1e6).toFixed(1)} million weights in ${layers.length} layers, for ${CONTEXT} tokens; built and filled in ${((performance.now() - start) / 1000).toFixed(1)} s`);

// --- The next token ---------------------------------------------------------------------------

// The network gives, at every position, a score for each of the 50,257 tokens: how well it
// would fit as the next one. predict() takes the whole context; the positions after the text
// hold token 0, which the positions before them never look at (attention is causal). The scores
// after the last token of the text become probabilities by a softmax.
async function nextTokens(text, count) {
    const tokens = tokenizer.encode(text);
    const padded = new Int32Array(CONTEXT);
    padded.set(tokens);
    using input = new gw.data.Tensor(padded, [1, CONTEXT], { "dtype": "int32" });
    using output = await model.predict(input);
    const scores = (await output.data()).subarray((tokens.length - 1) * GPT2.vocabulary, tokens.length * GPT2.vocabulary);
    const largest = scores.reduce((a, b) => Math.max(a, b));
    const total = scores.reduce((sum, score) => sum + Math.exp(score - largest), 0);
    return Array.from(scores, (score, token) => ({ token, "probability": Math.exp(score - largest) / total }))
        .sort((a, b) => b.probability - a.probability).slice(0, count);
}
const question = "The capital of France is";
console.log(`\nAfter "${question}", the likeliest tokens:`);
for (const { token, probability } of await nextTokens(question, 5)) {
    console.log(`  ${JSON.stringify(tokenizer.decode([token])).padEnd(12)} ${(probability * 100).toFixed(1)}%`);
}

// --- Writing ----------------------------------------------------------------------------------

// generate() writes one token at a time: the scores after the text give the next token, which
// joins the text. The model was created with "generation" (model.mjs), so each new token goes
// through the layers once, and attention looks at the keys and values it kept of the tokens
// before. "onToken" gets each token as it is written; the tokenizer's decoder turns them into
// text, and holds back the bytes of a character that is not whole yet. "stop" ends the text at
// GPT-2's end-of-text token.
async function write(prompt, options) {
    const decoder = tokenizer.decoder();
    process.stdout.write(prompt);
    const begun = performance.now();
    // When the first token came: 0 until then.
    let first = 0;
    const written = await model.generate(tokenizer.encode(prompt), {
        ...options,
        "stop": tokenizer.id("<|endoftext|>"),
        "onToken": (token) => {
            first ||= performance.now();
            process.stdout.write(decoder.push(token));
        }
    });
    const each = written.length > 1 ? (performance.now() - first) / (written.length - 1) : 0;
    console.log(`${decoder.flush()}\n(${written.length} tokens: the first after ${((first - begun) / 1000).toFixed(1)} s, then ${each.toFixed(0)} ms each)`);
}

const prompt = process.argv[2] ?? "Hello, I'm a language model,";
const length = onCpu ? 40 : 120;

// Temperature 0 takes the likeliest token every time. The text is the same on every machine
// (and the same as PyTorch writes with these weights), and soon goes in circles: the likeliest
// continuation of a repeated sentence is the sentence again.
console.log("\nThe likeliest token every time (temperature 0):");
await write(prompt, { "length": 24, "temperature": 0 });

// A beam search keeps the 4 likeliest beginnings of the text at every step, not one: each grows
// by every token, and the 4 best of all those (by the sum of their tokens' log-probabilities) go
// on. The text it ends with is the likeliest it found, which taking the best token each time can
// miss: a less likely token may lead to likelier ones. It is the search of transformers'
// generate() with num_beams=4. Which beam wins is known only at the end, so there is no
// "onToken": the text comes at once.
console.log("\nThe likeliest of 4 beams:");
{
    const begun = performance.now();
    const written = await model.generate(tokenizer.encode(prompt), { "length": 24, "beams": 4, "stop": tokenizer.id("<|endoftext|>") });
    console.log(`${prompt}${tokenizer.decode(written)}\n(${written.length} tokens in ${((performance.now() - begun) / 1000).toFixed(1)} s)`);
}

// Drawing the token instead, by the probabilities, gives livelier text. A temperature below 1
// makes the likely tokens likelier, and "topK" leaves all but the 40 best out, so that none of
// the thousands of unlikely ones is ever drawn. The seed makes the same text on every run.
console.log("\nDrawn among the 40 likeliest (temperature 0.8):");
await write(prompt, { length, "temperature": 0.8, "topK": 40, "seed": 1 });

await model.dispose();
// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
