// The "js" backend on several threads in a page, from the built bundle: its workers start on the
// bundle, and the page's main thread, which may not block, spins while they compute. A model
// trains as on one thread. Leaves { ok, losses } or { skipped } or { error } in window.outcome
// for tests/browser.test.js.

// A small model of Dense layers, large enough for the threads to share its products, trained on
// made-up data: the training losses of each epoch.
async function train(gw, threads) {
    const resource = await gw.backend.addResource({ "backend": "js", "options": { threads } });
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
        const one = await train(gw, 1);
        const three = await train(gw, 3);
        document.getElementById("log").textContent = `1 thread: ${one.join(", ")}\n3 threads: ${three.join(", ")}\n`;
        return { "ok": one.every((loss, epoch) => Object.is(loss, three[epoch])), "losses": { one, three } };
    } catch (error) {
        return { "error": String(error?.stack ?? error) };
    }
})();
