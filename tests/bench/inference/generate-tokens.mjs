// Times writing tokens with generate() where the vocabulary is GPT-2's, 50,257 tokens: a token, and
// a prompt's first one, for each way of choosing (temperature 0, topK 50, every token drawn, and 4
// beams where generate() takes them). Beside it, apart: a decoder's step with its scores read whole
// to the host, and the host's choice on such a row (sampleToken(), src/model/generation/sampling.js),
// so that what the choice costs shows beside the step. Then, on each resource apart from a model:
// reading a row of scores, choosing there (argMax, topK, argSort, a beam step's top of 4 rows) with
// the results read, and a prompt's scores read whole or at its last step. The models: GPT-2 small's port
// (tests/zoo/models/gpt2.js) at made-up weights, and "tiny", the same with two blocks of width 64,
// whose token is mostly its scores. Step 1 of docs/plans/done/2026-12-30-beam-search.md.
//
//   node tests/bench/inference/generate-tokens.mjs                   every backend at hand, both models
//   node tests/bench/inference/generate-tokens.mjs --backends cuda,vulkan --models tiny
//   node tests/bench/inference/generate-tokens.mjs --threads 8       threads of the CPU backends (default 1)
//   node tests/bench/inference/generate-tokens.mjs --context 1024    the models' context (default 256)
//   node tests/bench/inference/generate-tokens.mjs --prompt 32       the prompt's tokens (default 32)
//   node tests/bench/inference/generate-tokens.mjs --tokens 16       tokens written per run (default 16)
//   node tests/bench/inference/generate-tokens.mjs --runs 5          runs per case, the median (default 5)
//   node tests/bench/inference/generate-tokens.mjs --cases greedy,topk,sample,beams
//
// It uses the sources (src/).

import gw from "../../../src/index.js";
import { Random } from "../../../src/core/random.js";
import { sampleToken, samplingOptions } from "../../../src/model/generation/sampling.js";
import { gpt2 } from "../../zoo/models/gpt2.js";

const VOCABULARY = 50257;
const MODELS = {
    "gpt2": { "width": 768, "layers": 12, "heads": 12 },
    "tiny": { "width": 64, "layers": 2, "heads": 4 }
};
const CASES = {
    "greedy": { "temperature": 0 },
    "topk": { "topK": 50, "seed": 1 },
    "sample": { "seed": 1 },
    "beams": { "beams": 4 }
};

function parse(argv) {
    const options = { "backends": ["js", "wasm", "webgpu", "vulkan", "cuda"], "models": ["tiny", "gpt2"], "threads": 1, "context": 256, "prompt": 32, "tokens": 16, "runs": 5, "cases": Object.keys(CASES) };
    for (let index = 0; index < argv.length; index += 2) {
        const [name, value] = [argv[index], argv[index + 1]];
        const key = name.slice(2);
        if (["backends", "models", "cases"].includes(key)) {
            options[key] = value.split(",");
        } else if (["threads", "context", "prompt", "tokens", "runs"].includes(key)) {
            options[key] = Number(value);
        } else {
            throw new Error(`Unknown option ${name}. See the comment at the top of this file.`);
        }
    }
    return options;
}

const median = (times) => [...times].sort((a, b) => a - b)[Math.floor(times.length / 2)];
const format = (time) => (time === null ? "-" : time.toFixed(time < 10 ? 2 : 1));

// The prompt: made-up tokens of the whole vocabulary.
const promptOf = (length) => Array.from({ length }, (_, index) => (index * 7919 + 11) % VOCABULARY);

// A case of generate(): its times { prompt, token } in milliseconds (medians), or null where the
// model's generate() does not take the case's options. A token's time is the time between two
// tokens given to onToken; with beams, which take no onToken, the time of the tokens after the
// first, over their number.
async function timeCase(model, prompt, options, { tokens, runs }) {
    const prompts = [];
    const between = [];
    try {
        for (let run = 0; run < runs + 1; run++) {
            const start = performance.now();
            if (options.beams) {
                await model.generate(prompt, { ...options, "length": 1 });
                const first = performance.now();
                await model.generate(prompt, { ...options, "length": tokens + 1 });
                const all = performance.now();
                if (run > 0) {
                    prompts.push(first - start);
                    between.push((all - first - (first - start)) / tokens);
                }
                continue;
            }
            const times = [];
            await model.generate(prompt, { ...options, "length": tokens + 1, "onToken": () => times.push(performance.now()) });
            // The first run warms up.
            if (run > 0) {
                prompts.push(times[0] - start);
                between.push(...times.slice(1).map((time, index) => time - times[index]));
            }
        }
    } catch (error) {
        if (error instanceof TypeError && /options|beams/.test(error.message)) {
            return null;
        }
        throw error;
    }
    return { "prompt": median(prompts), "token": median(between) };
}

// A decoder's prompt and steps, with the scores read whole to the host: { prompt, step } medians,
// and a row of the scores for the choice.
async function timeDecoder(model, prompt, { tokens, runs }) {
    const decoder = model.decoder();
    const prompts = [];
    const steps = [];
    let row = null;
    for (let run = 0; run < runs + 1; run++) {
        await decoder.reset();
        let start = performance.now();
        let scores = await decoder.feed(prompt);
        await scores.data();
        if (run > 0) {
            prompts.push(performance.now() - start);
        }
        for (let token = 0; token < tokens; token++) {
            scores.dispose();
            start = performance.now();
            scores = await decoder.feed([token]);
            row = await scores.data();
            if (run > 0) {
                steps.push(performance.now() - start);
            }
        }
        scores.dispose();
    }
    await decoder.dispose();
    return { "prompt": median(prompts), "step": median(steps), row };
}

// The host's choice on `row` with the options of a case: the median of `count` choices.
function timeChoice(row, options, count = 21) {
    const checked = samplingOptions(options);
    const random = new Random(checked.seed, "generate");
    const times = [];
    for (let index = 0; index < count; index++) {
        const start = performance.now();
        sampleToken(row, 0, row.length, checked, random);
        times.push(performance.now() - start);
    }
    return median(times);
}

// Made-up scores of the vocabulary, with ties: `rows` rows of it.
function madeUpScores(rows) {
    let seed = 12345;
    return Float32Array.from({ "length": rows * VOCABULARY }, () => {
        seed = (seed * 1103515245 + 12345) >>> 0;
        return Math.round((seed / 2 ** 32 * 2 - 1) * 800) / 100;
    });
}

// What the choice reads and does on `resource` by itself, apart from a model: medians in
// milliseconds of reading scores whole, of ways of choosing on the resource with their results
// read (Computations), and of a prompt's scores [1, context, tokens] read whole or at one step.
async function timeOnResource(resource, { context, runs }) {
    const place = async (values, shape, dtype) => {
        const tensor = new gw.data.Tensor(values, shape, dtype ? { dtype } : {});
        return resource.startsWith("js") || resource.startsWith("wasm") ? tensor : tensor.to(resource);
    };
    const row = await place(madeUpScores(1), [1, 1, VOCABULARY]);
    const rows = await place(madeUpScores(4), [4, 1, VOCABULARY]);
    const running = await place(new Float32Array([0, -1e9, -1e9, -1e9]), [4, 1, 1]);
    const prompt = await place(new Float32Array(context * VOCABULARY).fill(1.5), [1, context, VOCABULARY]);
    const last = await place(new Int32Array([31]), [1], "int32");
    const computations = [];
    const ways = {
        "read a row": () => [row],
        "argMax, its score": [(ops, x) => {
            const at = ops.argMax(x, -1, true);
            return [at, ops.takeAlong(x, at, -1)];
        }, row],
        "topK 50, argTopK": [(ops, x) => [ops.topK(x, 50), ops.argTopK(x, 50)], row],
        "argSort, sort": [(ops, x) => {
            const order = ops.argSort(x, -1, true);
            return [order, ops.takeAlong(x, order, -1)];
        }, row],
        "read 4 rows": () => [rows],
        "4 rows: top 8 of logSoftmax + score": [(ops, x, scores) => {
            const sums = ops.add(ops.logSoftmax(x, -1), scores);
            return [ops.topK(sums, 8), ops.argTopK(sums, 8)];
        }, rows, running],
        "prompt: read whole": () => [prompt],
        "prompt: one step": [(ops, x, at) => ops.indexSelect(x, at, 1), prompt, last]
    };
    const times = {};
    for (const [name, way] of Object.entries(ways)) {
        let run = way;
        if (Array.isArray(way)) {
            const [call, ...inputs] = way;
            const computation = new gw.ops.Computation({ call, resource });
            computations.push(computation);
            run = async () => [await computation.run(inputs)].flat();
        }
        const taken = [];
        for (let index = 0; index < runs * 4 + 3; index++) {
            const start = performance.now();
            const results = await run();
            await Promise.all(results.map((result) => result.data()));
            if (Array.isArray(way)) {
                results.forEach((result) => result.dispose());
            }
            if (index >= 3) {
                taken.push(performance.now() - start);
            }
        }
        times[name] = median(taken);
    }
    computations.forEach((computation) => computation.dispose());
    [row, rows, running, prompt, last].forEach((tensor) => tensor.dispose());
    return times;
}

const options = parse(process.argv.slice(2));
console.log(`GPT-2's vocabulary (${VOCABULARY}), context ${options.context}, a prompt of ${options.prompt}, ${options.tokens} tokens a run, ${options.runs} runs; CPU threads ${options.threads}; medians in milliseconds`);
console.log("backend  model  case     prompt   token  | decoder: prompt    step  | host choice");
const apart = [];
for (const backend of options.backends) {
    const cpu = backend === "js" || backend === "wasm";
    let resource;
    try {
        resource = await gw.backend.addResource({ backend, ...(cpu ? { "options": { "threads": options.threads } } : {}) });
    } catch (error) {
        console.log(`${backend.padEnd(7)}  not available: ${error.message.split("\n")[0]}`);
        continue;
    }
    for (const name of options.models) {
        const { input, output } = gpt2(gw, { "steps": options.context, ...MODELS[name] });
        const model = await gw.model.create({ "inputs": [input], "outputs": [output], "generation": true, "resources": [resource] });
        const prompt = promptOf(options.prompt);
        const decoder = await timeDecoder(model, prompt, options);
        for (const kind of options.cases) {
            const times = await timeCase(model, prompt, CASES[kind], options);
            const choice = kind === "beams" ? null : timeChoice(decoder.row, CASES[kind]);
            console.log([backend.padEnd(7), name.padEnd(5), kind.padEnd(7), format(times?.prompt ?? null).padStart(7), format(times?.token ?? null).padStart(7),
                "|", format(decoder.prompt).padStart(15), format(decoder.step).padStart(7), " |", format(choice).padStart(11)].join("  "));
        }
        await model.dispose();
    }
    apart.push([backend, await timeOnResource(resource, options)]);
    await gw.backend.removeResource(resource);
}
// The read and the choice apart, on each resource: a row of the vocabulary's scores [1, 1, tokens].
if (apart.length > 0) {
    const names = Object.keys(apart[0][1]);
    console.log(`\nOn the resource, apart from a model (a row of ${VOCABULARY} scores, its results read; the prompt [1, ${options.context}, ${VOCABULARY}]):`);
    console.log(["".padEnd(37), ...apart.map(([backend]) => backend.padStart(8))].join(""));
    for (const name of names) {
        console.log([name.padEnd(37), ...apart.map(([, times]) => format(times[name]).padStart(8))].join(""));
    }
}
