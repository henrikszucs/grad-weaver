// Runs the cases of ../webgl-cases/ in this page, on "webgl2" and on "webgl", and leaves the
// outcome in `window.outcome` (a Promise) for tests/browser-webgl.test.js:
// { results: [{ name, ok, error, skipped }], renderers }, or { error }.

import { probeContext } from "../../src/backend/webgl/context.js";
import { BACKENDS, cases, openDevices } from "../webgl-cases/index.js";

const log = (text) => {
    document.getElementById("log").textContent += `${text}\n`;
};

async function main() {
    const results = [];
    const renderers = {};
    for (const backend of Object.keys(BACKENDS)) {
        const devices = await openDevices(backend);
        if (!devices) {
            results.push({ "name": `${backend}: its cases`, "ok": true, "skipped": `the "${backend}" backend is not available in this browser` });
            continue;
        }
        renderers[backend] = probeContext(backend === "webgl2" ? 2 : 1).software ? "software" : "hardware";
        for (const { name, run } of cases) {
            const label = `${backend}: ${name}`;
            try {
                const outcome = await run(devices);
                results.push({ "name": label, "ok": true, "skipped": outcome?.skipped ?? null });
                log(`ok: ${label}`);
            } catch (error) {
                results.push({ "name": label, "ok": false, "error": String(error?.stack ?? error) });
                log(`FAILED: ${label}: ${error?.message}`);
            }
        }
        devices.close();
    }
    return { results, renderers };
}

window.outcome = main().catch((error) => ({ "error": String(error?.stack ?? error) }));
