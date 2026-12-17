// Timing WebGL draws in a page of the browser benchmarks (browser-profile-page.mjs,
// browser-kernels-page.mjs), from outside the library's sources (src/): each draw of a WebGL device
// on the GPU, with a timer query (EXT_disjoint_timer_query_webgl2, or EXT_disjoint_timer_query on
// WebGL 1: Chromium has them, Firefox and WebKit do not), and on the CPU, the time it takes to
// make it. A draw counts towards the label of its program, which its kernel gives
// (kernels/helpers.js: an op, the shape of its result, the pass; fused(...) for a fused group).
// A GPU may run draws that do not depend on each other side by side, and a timer query then counts
// some of one draw's time towards another: the sum stays right, not the share of each. Timing
// `serial`ly, each draw is waited for (gl.finish()) before the next is made.

import { WebGlDevice } from "../../../src/backend/webgl/device/index.js";

// A program's handle -> its label.
const labels = new WeakMap();
// The draws made while timing: { label, cpu, query, timer }; null while not timing.
let recorded = null;
// The draw under way, which drawArrays() gives its query.
let current = null;
// Whether each draw is waited for.
let serial = false;

// A context's timer queries, the same on both versions; null where it has none.
const timers = new WeakMap();
function timerOf(gl) {
    if (!timers.has(gl)) {
        const two = gl.getExtension("EXT_disjoint_timer_query_webgl2");
        const one = two ? null : gl.getExtension("EXT_disjoint_timer_query");
        timers.set(gl, two ? {
            "create": () => gl.createQuery(),
            "begin": (query) => gl.beginQuery(two.TIME_ELAPSED_EXT, query),
            "end": () => gl.endQuery(two.TIME_ELAPSED_EXT),
            "available": (query) => gl.getQueryParameter(query, gl.QUERY_RESULT_AVAILABLE),
            "result": (query) => gl.getQueryParameter(query, gl.QUERY_RESULT),
            "remove": (query) => gl.deleteQuery(query),
            "disjoint": () => gl.getParameter(two.GPU_DISJOINT_EXT)
        } : one ? {
            "create": () => one.createQueryEXT(),
            "begin": (query) => one.beginQueryEXT(one.TIME_ELAPSED_EXT, query),
            "end": () => one.endQueryEXT(one.TIME_ELAPSED_EXT),
            "available": (query) => one.getQueryObjectEXT(query, one.QUERY_RESULT_AVAILABLE_EXT),
            "result": (query) => one.getQueryObjectEXT(query, one.QUERY_RESULT_EXT),
            "remove": (query) => one.deleteQueryEXT(query),
            "disjoint": () => gl.getParameter(one.GPU_DISJOINT_EXT)
        } : null);
    }
    return timers.get(gl);
}

const { program, draw } = WebGlDevice.prototype;
WebGlDevice.prototype.program = function (source, inputs, label = "(no label)") {
    const handle = program.call(this, source, inputs, label);
    if (!labels.has(handle)) {
        labels.set(handle, label);
    }
    return handle;
};
WebGlDevice.prototype.draw = function (handle, inputs, outputs) {
    if (recorded === null) {
        return draw.call(this, handle, inputs, outputs);
    }
    current = { "label": labels.get(handle) ?? "(no label)", "cpu": 0, "query": null, "timer": null };
    const start = performance.now();
    try {
        return draw.call(this, handle, inputs, outputs);
    } finally {
        current.cpu = performance.now() - start;
        recorded.push(current);
        current = null;
    }
};
for (const context of [globalThis.WebGL2RenderingContext, globalThis.WebGLRenderingContext].filter(Boolean)) {
    const { drawArrays } = context.prototype;
    context.prototype.drawArrays = function (...args) {
        const timer = current === null ? null : timerOf(this);
        if (timer === null) {
            return drawArrays.apply(this, args);
        }
        current.timer = timer;
        current.query = timer.create();
        timer.begin(current.query);
        drawArrays.apply(this, args);
        timer.end();
        if (serial) {
            this.finish();
        }
        return undefined;
    };
}

// Starts timing the draws of every WebGL device; `serial`: each waited for before the next.
export function startTiming({ serial: wait = false } = {}) {
    recorded = [];
    serial = wait;
}

/**
 * Stops timing, and waits for the GPU's times of the draws since startTiming(), whose queries
 * end in the order they were made. Resolves to { draws: [{ label, cpu, gpu }] in order, times in
 * milliseconds, timed (false where the context has no timer queries), disjoint (true where the
 * GPU's timer was disturbed meanwhile: the times may be wrong) }.
 */
export async function stopTiming() {
    const draws = recorded;
    recorded = null;
    serial = false;
    const timed = draws.filter((each) => each.query !== null);
    const last = timed.at(-1);
    while (last && !last.timer.available(last.query)) {
        await new Promise((resolve) => setTimeout(resolve, 5));
    }
    for (const each of timed) {
        each.gpu = Number(each.timer.result(each.query)) / 1e6;
        each.timer.remove(each.query);
    }
    return {
        "draws": draws.map(({ label, cpu, gpu = 0 }) => ({ label, cpu, gpu })),
        "timed": timed.length > 0,
        "disjoint": timed.some((each) => each.timer.disjoint())
    };
}

// The draws per program, over `count` runs: [{ label, draws, gpu, cpu }] per run, by GPU time.
export function perProgram(draws, count) {
    const programs = new Map();
    for (const { label, cpu, gpu } of draws) {
        const row = programs.get(label) ?? { label, "draws": 0, "gpu": 0, "cpu": 0 };
        row.draws += 1 / count;
        row.gpu += gpu / count;
        row.cpu += cpu / count;
        programs.set(label, row);
    }
    return [...programs.values()].sort((a, b) => b.gpu - a.gpu);
}
