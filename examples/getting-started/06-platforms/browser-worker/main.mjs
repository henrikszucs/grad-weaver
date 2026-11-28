// The browser, training in a Web Worker so that the page stays responsive. GradWeaver runs in
// worker.mjs; this page only starts it and shows what it reports.
//
// Run it:  npm run build && node examples/getting-started/06-platforms/serve.mjs
//          then open http://localhost:8080/examples/getting-started/06-platforms/browser-worker/
//
// GradWeaver also gives the page a chance to update during training on the page itself, but a
// worker keeps the page free for all of it, which matters for large models.

import { drawMap, log, showErrors } from "../shared/page.mjs";

showErrors();

// A clock that runs while the worker trains, to show that the page is not blocked.
const clock = document.querySelector("#clock");
const start = performance.now();
let training = true;
const tick = () => {
    if (clock) {
        clock.textContent = `${((performance.now() - start) / 1000).toFixed(1)} s`;
    }
    if (training) {
        requestAnimationFrame(tick);
    }
};
requestAnimationFrame(tick);

// A module worker, so that it can use import.
const worker = new Worker(new URL("worker.mjs", import.meta.url), { "type": "module" });
worker.addEventListener("message", ({ data }) => {
    if (data.type === "log") {
        log(data.text);
        return;
    }
    training = false;
    worker.terminate();
    if (data.type === "done") {
        drawMap(document.querySelector("#map"), data.map);
        log(`Accuracy ${(data.accuracy * 100).toFixed(1)}%, trained in ${data.seconds.toFixed(2)} s`);
    } else {
        log(`Error in the worker: ${data.message}`);
    }
});
// The worker could not start, e.g. because a file it imports is missing.
worker.addEventListener("error", (event) => {
    training = false;
    log(`The worker failed: ${event.message || "see the console"}`);
});
