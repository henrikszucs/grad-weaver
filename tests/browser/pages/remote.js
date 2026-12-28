// A page that trains on a resource of another GradWeaver instance: a Web Worker (remote-worker.js)
// offers its "js" resource over postMessage (gw.backend.createChannel() on both sides), as a page
// keeps its main thread free, or as it would reach a GPU of another machine over a WebSocket.
// The page runs the browser bundle (dist/gradweaver.browser.mjs), the worker the full one
// (dist/gradweaver.mjs), so the two builds share a resource. The model trains alike on the
// worker's resource, on one of the page's, and on both together as on two of the page's. Leaves
// { ok, losses } or { skipped } or { error } in window.outcome for tests/browser/browser.test.js.

// A small model with BatchNormalization, trained on made-up data: the training losses of each
// epoch, then its predictions for three samples.
async function train(gw, resources) {
    const input = new gw.layers.Input({ "shape": [16] });
    const hidden = new gw.layers.Dense({ "units": 32, "activation": "relu", "kernelInitializer": new gw.initializers.HeNormal({ "seed": 1 }) }).connect(input);
    const normalized = new gw.layers.BatchNormalization().connect(hidden);
    const output = new gw.layers.Dense({ "units": 4, "kernelInitializer": new gw.initializers.HeNormal({ "seed": 2 }) }).connect(normalized);
    const model = await gw.model.create({
        "inputs": [input],
        "outputs": [output],
        "losses": [new gw.losses.MeanSquaredError()],
        "optimizer": new gw.optimizers.Adam({ "learningRate": 0.01 }),
        resources
    });
    const sample = (i) => Array.from({ "length": 16 }, (_, k) => Math.sin(i + k));
    const dataset = new gw.data.Dataset(async (i) => ({
        "x": new gw.data.Tensor(sample(i), [16]),
        "y": new gw.data.Tensor(Array.from({ "length": 4 }, (_, k) => Math.cos(i * k)), [4])
    }), { "batch": 32 });
    dataset.add(...Array.from({ "length": 128 }, (_, i) => i));
    const logs = await model.fit(dataset, { "epochs": 3 });
    const probe = new gw.data.Tensor([0, 1, 2].flatMap(sample), [3, 16]);
    const predicted = await model.predict(probe);
    const predictions = Array.from(await predicted.data());
    probe.dispose();
    predicted.dispose();
    await model.dispose();
    return [...logs.map((log) => log.losses.train[0]), ...predictions];
}

window.outcome = (async () => {
    try {
        for (const file of ["/dist/gradweaver.browser.mjs", "/dist/gradweaver.mjs"]) {
            if (!(await fetch(file, { "method": "HEAD" })).ok) {
                return { "skipped": "dist/ is not built (npm run build)" };
            }
        }
        const { "default": gw } = await import("/dist/gradweaver.browser.mjs");
        const worker = new Worker("./remote-worker.js", { "type": "module" });
        const remote = await gw.backend.addResource({ "backend": "remote", "options": { "channel": gw.backend.createChannel(worker), "resource": "worker-cpu" } });
        const [local, other] = [await gw.backend.addResource({ "backend": "js" }), await gw.backend.addResource({ "backend": "js" })];
        const losses = {
            "on the worker": await train(gw, [remote]),
            "on the page": await train(gw, [local]),
            "on the page and the worker": await train(gw, [local, remote]),
            "on two of the page's": await train(gw, [local, other])
        };
        worker.terminate();
        document.getElementById("log").textContent = Object.entries(losses).map(([name, values]) => `${name}: ${values.join(", ")}`).join("\n");
        const same = (a, b) => a.length === b.length && a.every((value, i) => Object.is(value, b[i]));
        return { "ok": same(losses["on the worker"], losses["on the page"]) && same(losses["on the page and the worker"], losses["on two of the page's"]), losses };
    } catch (error) {
        // The message and the stack: WebKit's stack does not hold the message.
        return { "error": `${error}\n${error?.stack ?? ""}` };
    }
})();
