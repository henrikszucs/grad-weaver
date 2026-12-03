// Runs the cases of ../webgl-cases/ in this page, on "webgl2" and on "webgl" (with floats and with
// bytes in its textures), and leaves the outcome in `window.outcome` (a Promise) for
// tests/browser-webgl.test.js: { results: [{ name, ok, error, skipped }], renderers }, or { error }.

import { probeContext } from "../../src/backend/webgl/context.js";
import { cases, CONFIGURATIONS, openDevices } from "../webgl-cases/index.js";

const log = (text) => {
    document.getElementById("log").textContent += `${text}\n`;
};

async function main() {
    const results = [];
    const renderers = {};
    for (const configuration of CONFIGURATIONS) {
        const { backend } = configuration;
        const devices = await openDevices(configuration);
        if (!devices) {
            results.push({ "name": `${configuration.label}: its cases`, "ok": true, "skipped": `the "${backend}" backend is not available in this browser` });
            continue;
        }
        renderers[configuration.label] = probeContext(backend === "webgl2" ? 2 : 1).software ? "software" : "hardware";
        for (const { name, run } of cases) {
            const label = `${configuration.label}: ${name}`;
            try {
                const outcome = await run(devices);
                results.push({ "name": label, "ok": true, "skipped": outcome?.skipped ?? null });
                log(`ok: ${label}`);
            } catch (error) {
                // WebKit's stack holds no message: both.
                results.push({ "name": label, "ok": false, "error": `${error}\n${error?.stack ?? ""}` });
                log(`FAILED: ${label}: ${error?.message}`);
            }
        }
        devices.close();
    }
    return { results, renderers };
}

window.outcome = main().catch((error) => ({ "error": String(error?.stack ?? error) }));
