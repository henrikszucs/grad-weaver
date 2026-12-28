// Stable Diffusion 1.5, pretrained: a sentence in, a picture of 512 x 512 pixels out. Three
// networks trained by others, imported from their ONNX files: CLIP's text encoder reads the
// sentence, a U-Net of 860 million weights takes noise out of a small picture of 4 x 64 x 64
// numbers (the "latents") step by step, steered by the sentence, and a decoder makes the
// pixels of them. Shows gw.model.import() of ONNX files (one with its weights in a file beside
// it), a tokenizer, models that only predict, and a sampling loop on the GPU: tensors that stay
// there from step to step, and the sampler's arithmetic as a Computation (gw.ops.Computation).
//
// Run it:  node examples/image/stable-diffusion/main.mjs <folder> ["a sentence"] [--steps 25]
//              [--seed 7] [--out picture.png]
//
// <folder> holds the model's files, which this example does not download (4.2 GB; README.md
// says where they are and under which license):
//     tokenizer/vocab.json, tokenizer/merges.txt
//     text_encoder/model.onnx
//     unet/model.onnx, unet/weights.pb
//     vae_decoder/model.onnx
//
// It needs a GPU with about 6 GB of memory ("webgpu"; in Node, npm install webgpu), where a
// picture takes 20 seconds. On the CPU it is far slower: the U-Net predicts in about half a
// minute on "wasm" with 8 threads, and a picture asks it 50 times. README.md has the numbers.

import { openAsBlob, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { crc32, deflateSync } from "node:zlib";
import gw from "gradweaver";

// --- The command line ---------------------------------------------------------------------------

const args = process.argv.slice(2);
const option = (name, fallback) => {
    const at = args.indexOf(`--${name}`);
    return at < 0 ? fallback : args.splice(at, 2)[1];
};
const steps = Number(option("steps", 25));
const seedGiven = Number(option("seed", 7));
const out = resolve(option("out", "stable-diffusion.png"));
const [folder, prompt = "a photograph of an astronaut riding a horse"] = args;
if (folder === undefined || !Number.isInteger(steps) || steps < 1 || steps > 1000 || !Number.isInteger(seedGiven)) {
    console.error("Usage: node examples/image/stable-diffusion/main.mjs <folder of the ONNX files> [\"a sentence\"] [--steps 25] [--seed 7] [--out picture.png]");
    process.exit(1);
}

const resource = await gw.backend.addResource({ "backend": "auto" });
const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
console.log(`Drawing "${prompt}" on "${backend}", in ${steps} steps`);

const started = performance.now();
const seconds = (from) => `${((performance.now() - from) / 1000).toFixed(1)} s`;
const megabytes = async () => `${Math.round((await gw.memory()).bytes[resource] / 2 ** 20)} MB on the device`;

// An ONNX file as a model that predicts: without losses, import() makes no training step.
// `trainable: false` says that no weight will train, `shapes` gives the sizes the file leaves
// open (the batch stays open: null), and `files` gives a file beside model.onnx by its name: a
// Blob, from which each weight is read where it lies and sent to the device, so that the
// U-Net's 3.4 GB are never in JavaScript's memory as a whole.
async function importPart(name, options) {
    const from = performance.now();
    const model = await gw.model.import(await openAsBlob(join(folder, name, "model.onnx")), {
        "resources": [resource],
        "trainable": false,
        "files": (file) => openAsBlob(join(folder, name, file)),
        ...options
    });
    console.log(`${name}: imported in ${seconds(from)}`);
    return model;
}

// --- The sentence -------------------------------------------------------------------------------

// CLIP's tokenizer makes at most 77 numbers of a sentence: a start token, the words' pieces, and
// end tokens up to the length (`length` fills and cuts).
const LENGTH = 77;
const tokenizer = new gw.data.tokenizers.BytePair({
    "vocabulary": JSON.parse(readFileSync(join(folder, "tokenizer", "vocab.json"), "utf-8")),
    "merges": readFileSync(join(folder, "tokenizer", "merges.txt"), "utf-8"),
    "kind": "clip"
});

// Two sentences are read: none at all, and the prompt. The U-Net will be asked what noise it
// sees given each, and the difference is what the prompt asks for ("classifier-free guidance").
const ids = new Int32Array(2 * LENGTH);
ids.set(tokenizer.encode("", { "length": LENGTH }), 0);
ids.set(tokenizer.encode(prompt, { "length": LENGTH }), LENGTH);

// The text encoder gives 768 numbers for each of the 77 tokens. The file has a second output,
// one vector for the whole sentence, which Stable Diffusion does not use and the import cannot
// read (it picks rows across the batch): `outputs` names the one that is wanted.
const textEncoder = await importPart("text_encoder", { "shapes": { "input_ids": [null, LENGTH] }, "outputs": ["last_hidden_state"] });
let states;
{
    using tokens = new gw.data.Tensor(ids, [2, LENGTH], { "dtype": "int32" });
    using encoded = await textEncoder.predict(tokens);
    states = await encoded.data();
}
// A model that is not needed any more gives its memory back: the three are never held at once.
await textEncoder.dispose();

// Values on the resource: to() copies a tensor there (on the CPU it stays on the host). A model
// whose inputs are all on its GPU gives its outputs there too, so the sampling loop below reads
// nothing back until the picture is made.
async function onResource(values, shape) {
    using host = new gw.data.Tensor(values, shape);
    // Awaited here, so that `host` is freed once it is copied.
    return await host.to(resource);
}
const WIDTH = 768;
const nothing = await onResource(states.slice(0, LENGTH * WIDTH), [1, LENGTH, WIDTH]);
const sentence = await onResource(states.slice(LENGTH * WIDTH), [1, LENGTH, WIDTH]);

// --- The noise schedule --------------------------------------------------------------------------

// Training mixed pictures with noise at 1000 levels: at level t the mix is
// sqrt(kept[t]) · picture + sqrt(1 - kept[t]) · noise, where kept[t] is the product of
// (1 - beta) up to t, and beta rises from 0.00085 to 0.012 (evenly in its square root).
const LEVELS = 1000;
const kept = new Float64Array(LEVELS);
for (let t = 0, product = 1; t < LEVELS; t++) {
    const beta = (Math.sqrt(0.00085) + (Math.sqrt(0.012) - Math.sqrt(0.00085)) * t / (LEVELS - 1)) ** 2;
    product *= 1 - beta;
    kept[t] = product;
}
// Sampling visits `steps` of the levels, from the noisiest down: 961, 921, ..., 1 for 25 steps.
const stride = Math.floor(LEVELS / steps);
const levels = Array.from({ "length": steps }, (_, index) => (steps - 1 - index) * stride + 1);

// Normal random numbers from a seed, so that a seed and a sentence always give the same
// picture: uniform ones (mulberry32), two of which make a normal one (Box-Muller).
let seed = seedGiven;
function uniform() {
    seed = (seed + 0x6D2B79F5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}
const normal = () => Math.sqrt(-2 * Math.log(1 - uniform())) * Math.cos(2 * Math.PI * uniform());

// --- The sampling loop ----------------------------------------------------------------------------

// The U-Net takes the noisy latents, the level they are at, and the sentence's numbers, and
// names the noise in them. Its inputs are as the file has them: channels first.
const SIZE = 64;
const COUNT = 4 * SIZE * SIZE;
const GUIDANCE = 7.5;
const unet = await importPart("unet", { "shapes": { "sample": [null, 4, SIZE, SIZE], "timestep": [null], "encoder_hidden_states": [null, LENGTH, WIDTH] } });

// One step of DDIM (Song et al., 2020): the noise that the prompt asks for more than no sentence
// does, exaggerated; from it the picture that the latents would be without their noise; and that
// picture mixed with the same noise again, as much as the next level has. A Computation: written
// with the ops that layers use, compiled once into one step that runs where its tensors are, on
// the GPU. `now` and `then`, the levels' kept[], are numbers given at each run, which change from
// step to step without compiling it again.
const ddim = new gw.ops.Computation({
    "call": (ops, latents, noise, wanted, now, then) => {
        const guided = ops.add(noise, ops.mul(ops.sub(wanted, noise), GUIDANCE));
        const clean = ops.div(ops.sub(latents, ops.mul(ops.sqrt(ops.sub(1, now)), guided)), ops.sqrt(now));
        return ops.add(ops.mul(ops.sqrt(then), clean), ops.mul(ops.sqrt(ops.sub(1, then)), guided));
    },
    resource
});

let latents = await onResource(Float32Array.from({ "length": COUNT }, normal), [1, 4, SIZE, SIZE]);
const looping = performance.now();
let firstStep = 0;
for (const [step, level] of levels.entries()) {
    const timestep = await onResource(new Float32Array([level]), [1]);
    // The same latents twice: once beside no sentence, once beside the prompt. Two calls that
    // do not wait for each other overlap on a GPU; one call with a batch of two takes as long
    // (README.md has both).
    const [[plain], [asked]] = await Promise.all([unet.predict([latents, timestep, nothing]), unet.predict([latents, timestep, sentence])]);
    const next = level - stride;
    const following = await ddim.run([latents, plain, asked, kept[level], next >= 0 ? kept[next] : kept[0]]);
    // The tensors of this step are not needed any more: freed now, not when they are collected.
    [latents, timestep, plain, asked].forEach((tensor) => tensor.dispose());
    latents = following;
    if (step === 0) {
        // The first step also compiles the U-Net's shaders.
        firstStep = performance.now() - looping;
        console.log(`unet: first step in ${seconds(looping)}, ${await megabytes()}`);
    }
}
// Nothing was read back in the loop: a read waits for the GPU's work, so the loop's time is its
// time on the GPU only once a value is read.
await latents.data();
const perStep = steps > 1 ? (performance.now() - looping - firstStep) / (steps - 1) / 1000 : firstStep / 1000;
console.log(`unet: ${steps} steps of two predictions in ${seconds(looping)}, ${perStep.toFixed(2)} s a step after the first`);
[nothing, sentence].forEach((tensor) => tensor.dispose());
ddim.dispose();
await unet.dispose();

// --- The picture --------------------------------------------------------------------------------

// The decoder of the autoencoder (VAE) the latents were made with turns them into pixels, 8
// times as many in each direction. It was trained on latents 0.18215 times as large.
const decoder = await importPart("vae_decoder", { "shapes": { "latent_sample": [null, 4, SIZE, SIZE] } });
const PIXELS = 8 * SIZE;
const rgb = new Uint8Array(PIXELS * PIXELS * 3);
{
    const decoding = performance.now();
    // An eager op: one op on tensors, resolving to its result where they are.
    using scaled = await gw.ops.eager.div(latents, 0.18215);
    latents.dispose();
    using picture = await decoder.predict(scaled);
    // [1, 3, 512, 512], channels first, -1 (dark) to 1 (bright): to bytes, a pixel's three together.
    const values = await picture.data();
    for (let pixel = 0; pixel < PIXELS * PIXELS; pixel++) {
        for (let channel = 0; channel < 3; channel++) {
            rgb[pixel * 3 + channel] = Math.round(Math.min(Math.max(values[channel * PIXELS * PIXELS + pixel] / 2 + 0.5, 0), 1) * 255);
        }
    }
    console.log(`vae_decoder: decoded in ${seconds(decoding)}, ${await megabytes()}`);
}
await decoder.dispose();

// A PNG file by hand: a signature, then chunks (length, type, data, checksum): the header, the
// pixels (each row after a 0, "no filter", compressed with zlib), and the end.
function png(width, height, pixels) {
    const joined = (parts) => {
        const bytes = new Uint8Array(parts.reduce((sum, part) => sum + part.length, 0));
        parts.reduce((at, part) => (bytes.set(part, at), at + part.length), 0);
        return bytes;
    };
    const number = (value) => new Uint8Array([value >>> 24, value >>> 16, value >>> 8, value]);
    const chunk = (type, data) => {
        const body = joined([new TextEncoder().encode(type), data]);
        return joined([number(data.length), body, number(crc32(body))]);
    };
    // 8 bits a channel, colour type 2 (red, green, blue), no interlacing.
    const header = joined([number(width), number(height), [8, 2, 0, 0, 0]]);
    const rows = new Uint8Array(height * (1 + width * 3));
    for (let row = 0; row < height; row++) {
        rows.set(pixels.subarray(row * width * 3, (row + 1) * width * 3), row * (1 + width * 3) + 1);
    }
    return joined([[137, 80, 78, 71, 13, 10, 26, 10], chunk("IHDR", header), chunk("IDAT", deflateSync(rows)), chunk("IEND", [])]);
}

writeFileSync(out, png(PIXELS, PIXELS, rgb));
console.log(`\nThe picture is in ${out} (${seconds(started)} in all)`);

// Frees the device. A GPU backend in Node keeps the process alive until this is done.
await gw.backend.removeResource(resource);
