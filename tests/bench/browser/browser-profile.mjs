// Where a training step's time goes on WebGL: trains a benchmark of workloads.mjs on "webgl2" or
// "webgl" in headless Chromium, or else Microsoft Edge, and times each draw of the timed steps on
// the GPU (timer queries, which Chromium has and Firefox and WebKit do not). It prints, per step,
// the time a step takes, the GPU's time over all draws and the CPU's time making them, then the
// programs that took the most GPU time (each a kernel's pass: an op and the shape of its result,
// browser-profile-page.mjs), and the same summed per op.
//
//   node tests/bench/browser/browser-profile.mjs mnist-cnn                  one benchmark on "webgl2"
//   node tests/bench/browser/browser-profile.mjs mnist --backend webgl2,webgl:bytes
//   node tests/bench/browser/browser-profile.mjs mnist-cnn --steps 30 --top 40
//   node tests/bench/browser/browser-profile.mjs mnist-cnn --plan           also the kernels of the plan
//   node tests/bench/browser/browser-profile.mjs mnist-cnn --sequence       also the draws of a step in order
//   node tests/bench/browser/browser-profile.mjs mnist-cnn --serial         each draw waited for: see below
//   node tests/bench/browser/browser-profile.mjs mnist-cnn --kernels conv2dTranspose=webgl2.conv2dTranspose.direct
//                                             forces kernels (comma-separated op=kernel), to compare
//
// It runs the sources (src/), which it times from outside. The timer queries make each draw a
// little slower, so a step takes longer here than in browser.mjs. A GPU may run draws that do not
// depend on each other side by side, and a timer query then counts some of one draw's time
// towards another (browser-timing.mjs): the sum is right, the share of each program may not be.
// With --serial, each draw is waited for before the next: the shares are right, the step slower.

import { isDownloaded } from "../../../datasets/index.mjs";
import { launch, payloadOf, serve } from "./browser-server.mjs";
import { BENCHMARKS, samplesOf, WARMUP } from "../shared/workloads.mjs";

function parseOptions(args) {
    const options = { "names": [], "backends": ["webgl2"], "steps": 40, "top": 20, "plan": false, "sequence": false, "serial": false, "kernels": {} };
    for (let index = 0; index < args.length; index++) {
        const arg = args[index];
        if (arg === "--backend") {
            options.backends = (args[++index] ?? "").split(",").filter((name) => name !== "");
        } else if (arg === "--steps" || arg === "--top") {
            options[arg.slice(2)] = Number(args[++index]);
        } else if (arg === "--plan" || arg === "--sequence" || arg === "--serial") {
            options[arg.slice(2)] = true;
        } else if (arg === "--kernels") {
            options.kernels = Object.fromEntries((args[++index] ?? "").split(",").map((pair) => pair.split("=")));
        } else if (arg.startsWith("--")) {
            throw new Error(`Unknown option ${arg}.`);
        } else if (!BENCHMARKS[arg]) {
            throw new Error(`There is no benchmark "${arg}". The benchmarks: ${Object.keys(BENCHMARKS).join(", ")}.`);
        } else {
            options.names.push(arg);
        }
    }
    if (!Number.isInteger(options.steps) || options.steps <= WARMUP || !Number.isInteger(options.top) || options.top < 1) {
        throw new Error(`--steps must be a whole number above ${WARMUP}, and --top one of at least 1.`);
    }
    if (options.names.length === 0) {
        throw new Error(`Name a benchmark: ${Object.keys(BENCHMARKS).join(", ")}.`);
    }
    return options;
}

const options = parseOptions(process.argv.slice(2));
const payloads = new Map();
for (const name of options.names) {
    const benchmark = BENCHMARKS[name];
    if (await isDownloaded(benchmark.dataset)) {
        payloads.set(name, payloadOf(await samplesOf(benchmark), options.steps * benchmark.batch));
    } else {
        console.log(`${name}: no dataset ${benchmark.dataset}`);
    }
}

const ms = (value) => value.toFixed(2).padStart(8);
const table = (rows, total) => {
    console.log(`  ${"draws".padStart(6)}  ${"GPU ms".padStart(8)}  ${"share".padStart(5)}  ${"CPU ms".padStart(8)}  program`);
    for (const row of rows) {
        console.log(`  ${row.draws.toFixed(1).padStart(6)}  ${ms(row.gpu)}  ${`${Math.round(row.gpu / total * 100)}%`.padStart(5)}  ${ms(row.cpu)}  ${row.label}`);
    }
};

const server = await serve(payloads);
const browser = await launch([]);
try {
    const page = await browser.newPage();
    await page.goto(`${server.url}/tests/bench/browser/browser-profile.html`);
    await page.waitForFunction(() => window.environment !== undefined);
    const environment = await page.evaluate(() => window.environment);
    console.log(`GradWeaver ${environment.library} (sources) in ${environment.browser}; WebGL: ${environment.renderer}`);
    console.log(`${options.steps} steps per benchmark, the first ${WARMUP} not timed; times in milliseconds per step\n`);
    for (const name of payloads.keys()) {
        for (const backend of options.backends) {
            const profile = await page.evaluate(([benchmark, which, settings]) => window.profileBenchmark(benchmark, which, settings), [name, backend, { "steps": options.steps, "kernels": options.kernels, "serial": options.serial }]);
            if (profile.skipped) {
                console.log(`${name} on ${backend}: ${profile.skipped}\n`);
                continue;
            }
            console.log(`${name} on ${backend}: ${profile.msPerStep.toFixed(1)} ms a step; the GPU drew for ${profile.gpuPerStep.toFixed(1)} ms, the CPU made ${profile.drawsPerStep.toFixed(0)} draws in ${profile.cpuPerStep.toFixed(1)} ms${profile.disjoint ? " (the GPU's timer was disturbed: the times may be wrong)" : ""}`);
            console.log(`The ${Math.min(options.top, profile.programs.length)} programs that took the most GPU time:`);
            table(profile.programs.slice(0, options.top), profile.gpuPerStep);
            const ops = new Map();
            for (const row of profile.programs) {
                const label = row.label.replace(/ \[.*$/, "").replace(/^fused\(.*$/, "fused element-wise groups");
                const sum = ops.get(label) ?? { label, "draws": 0, "gpu": 0, "cpu": 0 };
                sum.draws += row.draws;
                sum.gpu += row.gpu;
                sum.cpu += row.cpu;
                ops.set(label, sum);
            }
            console.log("Per op:");
            table([...ops.values()].sort((a, b) => b.gpu - a.gpu), profile.gpuPerStep);
            if (options.plan) {
                console.log("The kernels of the plan:");
                for (const [kernel, count] of Object.entries(profile.kernels).sort((a, b) => b[1] - a[1])) {
                    console.log(`  ${String(count).padStart(4)}  ${kernel}`);
                }
            }
            if (options.sequence) {
                console.log("The draws of the last step, in order:");
                for (const { label, gpu } of profile.sequence) {
                    console.log(`  ${ms(gpu)}  ${label}`);
                }
            }
            console.log("");
        }
    }
} finally {
    await browser.close();
    server.close();
}
