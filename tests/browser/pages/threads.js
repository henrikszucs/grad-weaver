// The CPU backends, "js" and "wasm", in a page, from the browser bundle
// (dist/gradweaver.browser.mjs), on one thread and on several: the workers start on the bundle's
// own file, and the page's main thread, which may not block, waits for them asynchronously
// (Atomics.waitAsync), so that a step returns a Promise and the page is free while they compute;
// "wasm" keeps everything in a WebAssembly memory, shared with the workers. A model trains alike
// on all four. Then, from the sources, that a step on threads lets other work of the page run
// while it computes, and that the workers start on a workerUrl. Leaves { ok, losses } or
// { skipped } or { error } in window.outcome for tests/browser/browser.test.js.

// A small model of Dense layers, large enough for the threads to share its products, trained on
// made-up data: the training losses of each epoch.
async function train(gw, backend, threads) {
    const resource = await gw.backend.addResource({ backend, "options": { threads } });
    const listed = gw.backend.listResources().find((info) => info.id === resource).threads;
    if (listed !== threads) {
        throw new Error(`listResources() shows ${listed} threads, not ${threads}.`);
    }
    const input = new gw.layers.Input({ "shape": [256] });
    const hidden = new gw.layers.Dense({ "units": 512, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
    const output = new gw.layers.Dense({ "units": 8, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(hidden);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam(),
        "resources": [resource]
    });
    const dataset = new gw.data.Dataset(async (i) => ({
        "x": new gw.data.Tensor(Array.from({ "length": 256 }, (_, k) => Math.sin(i + k)), [256]),
        "y": new gw.data.Tensor(Array.from({ "length": 8 }, (_, k) => Math.cos(i * k)), [8])
    }), { "batch": 64 });
    dataset.add(...Array.from({ "length": 256 }, (_, i) => i));
    const logs = await model.fit(dataset, { "epochs": 2 });
    model.dispose();
    await gw.backend.removeResource(resource);
    return logs.map((log) => log.losses.train[0]);
}

// From the sources: a page's main thread waits for its threads asynchronously, and while a step
// computes, other work of the page runs; the step's results are the interpreter's.
async function checkFreeThread() {
    const { waitsAsynchronously } = await import("/src/backend/cpu/threads/start.js");
    if (!waitsAsynchronously()) {
        throw new Error("A page's main thread does not wait for its threads asynchronously.");
    }
    const { "default": wasm } = await import("/src/backend/wasm/index.js");
    const { Executable } = await import("/src/core/runtime/executable/index.js");
    const { run } = await import("/src/core/runtime/interpreter.js");
    const { createBuilder } = await import("/src/core/graph/builder.js");
    const { Graph } = await import("/src/core/graph/graph.js");
    const { Tensor, VALUES } = await import("/src/core/tensor/index.js");
    const device = await wasm.createDevice({ "resource": "page", "options": { "threads": 3 } });
    const graph = new Graph();
    const ops = createBuilder(graph);
    // A product of 1,024 x 1,024: at 512 x 512 three threads ended the step within a timer's delay
    // on an i7-12700KF, and in about one run of ten WebKit ran the timer after all three steps.
    const n = 1024;
    const fetch = ops.matmul(ops.input("a", [n, n]), ops.input("b", [n, n]));
    const values = () => new Tensor(Array.from({ "length": n * n }, (_, i) => Math.sin(i)), [n, n]);
    const feeds = { "a": values(), "b": values() };
    const executable = new Executable(graph, { "fetches": [fetch] }, { "backend": "wasm", device });
    // A timer only runs where the step gave the thread back. Workers that end the job before the
    // page's thread starts to wait leave it nothing to wait for, and the step ends before the
    // timer (WebKit, on a busy machine): up to three steps, of which one must let the timer in.
    let actual;
    let events = [];
    for (let attempt = 0; attempt < 3 && events.join(", ") !== "other work, step done"; attempt++) {
        events = [];
        setTimeout(() => events.push("other work"), 0);
        const running = executable.run({ feeds });
        if (!(running instanceof Promise)) {
            throw new Error("A step on threads does not return a Promise on a page's main thread.");
        }
        [actual] = await running;
        events.push("step done");
        await new Promise((resolve) => setTimeout(resolve, 0));
    }
    if (events.join(", ") !== "other work, step done") {
        throw new Error(`The page's thread was not free while the step computed: ${events.join(", ")}.`);
    }
    const [expected] = run(graph, { feeds, "fetches": [fetch] });
    if (!actual[VALUES].every((value, i) => Object.is(value, expected[VALUES][i]))) {
        throw new Error("A step on threads gave other results than the interpreter.");
    }
    executable.dispose();
    device.destroy();
}

// From the sources: the workerUrl option, a URL relative to the page, names the module that the
// workers start on, and a job runs on them; a module that is not the library is refused.
async function checkWorkerUrl() {
    const { "default": js } = await import("/src/backend/js/index.js");
    const device = await js.createDevice({ "resource": "worker-url", "options": { "threads": 2, "workerUrl": "/src/index.js" } });
    const x = new Float32Array(new SharedArrayBuffer(4 * 4096)).fill(1);
    const output = new Float32Array(new SharedArrayBuffer(4 * 64));
    await device.pool.run("reduce", { "reduction": { "op": "sum", "smallest": -Infinity, "wrapped": false }, "x": { "data": x, "shape": [64, 64] }, "axes": [1], "split": "slices", "count": 64, output }, output);
    device.destroy();
    if (device.threads !== 1 || !output.every((sum) => sum === 64)) {
        throw new Error("The workers that started on the workerUrl did not compute a job.");
    }
    const refused = await js.createDevice({ "resource": "worker-url", "options": { "threads": 2, "workerUrl": 5 } }).then(() => null, (error) => error);
    if (!(refused instanceof TypeError) || !refused.message.includes("workerUrl")) {
        throw new Error(`A workerUrl that is no URL was not refused: ${refused}.`);
    }
}

window.outcome = (async () => {
    try {
        if (!(await fetch("/dist/gradweaver.browser.mjs", { "method": "HEAD" })).ok) {
            return { "skipped": "dist/ is not built (npm run build)" };
        }
        if (!globalThis.crossOriginIsolated) {
            throw new Error("The page is not cross-origin isolated, which SharedArrayBuffer needs.");
        }
        const { "default": gw } = await import("/dist/gradweaver.browser.mjs");
        const losses = {};
        for (const backend of ["js", "wasm"]) {
            for (const threads of [1, 3]) {
                losses[`${backend}, ${threads} thread${threads === 1 ? "" : "s"}`] = await train(gw, backend, threads);
            }
        }
        document.getElementById("log").textContent = Object.entries(losses).map(([name, values]) => `${name}: ${values.join(", ")}`).join("\n");
        await checkFreeThread();
        await checkWorkerUrl();
        const [first, ...others] = Object.values(losses);
        return { "ok": others.every((values) => values.every((loss, epoch) => Object.is(loss, first[epoch]))), losses };
    } catch (error) {
        // The message and the stack: WebKit's stack does not hold the message.
        return { "error": `${error}\n${error?.stack ?? ""}` };
    }
})();
