// The CPU backends, "js" and "wasm", in a page, from the built bundle, on one thread and on
// several: the workers start on the bundle, and the page's main thread, which may not block, spins
// while they compute; "wasm" keeps everything in a WebAssembly memory, shared with the workers.
// A model trains alike on all four. Leaves { ok, losses } or { skipped } or { error } in
// window.outcome for tests/browser.test.js.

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

window.outcome = (async () => {
    try {
        if (!(await fetch("/dist/gradweaver.mjs", { "method": "HEAD" })).ok) {
            return { "skipped": "dist/ is not built (npm run build)" };
        }
        if (!globalThis.crossOriginIsolated) {
            throw new Error("The page is not cross-origin isolated, which SharedArrayBuffer needs.");
        }
        const { "default": gw } = await import("/dist/gradweaver.mjs");
        const losses = {};
        for (const backend of ["js", "wasm"]) {
            for (const threads of [1, 3]) {
                losses[`${backend}, ${threads} thread${threads === 1 ? "" : "s"}`] = await train(gw, backend, threads);
            }
        }
        document.getElementById("log").textContent = Object.entries(losses).map(([name, values]) => `${name}: ${values.join(", ")}`).join("\n");
        const [first, ...others] = Object.values(losses);
        return { "ok": others.every((values) => values.every((loss, epoch) => Object.is(loss, first[epoch]))), losses };
    } catch (error) {
        return { "error": String(error?.stack ?? error) };
    }
})();
