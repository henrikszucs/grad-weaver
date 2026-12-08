// Runs the conformance sweep (../conformance/gpu.js) in this page on the configurations that the
// URL's `on` names, by their labels ("webgpu", and WebGL's: "webgl2", "webgl", "webgl bytes"),
// and leaves the outcome in `window.outcome` (a Promise) for the browser tests
// (browser-conformance.test.js, browser-engines-conformance.test.js): { results: [{ name, ok,
// error, skipped }], ran }, where `ran` says what each configuration ran on; or { error }.

import { probeContext } from "../../src/backend/webgl/context.js";
import { openDevices } from "../webgpu-cases/checks.js";
import { cases as webgpuCases } from "../webgpu-cases/conformance.js";
import { cases as webglCases } from "../webgl-cases/conformance.js";
import { CONFIGURATIONS, openDevices as openWebGL } from "../webgl-cases/index.js";

const log = (text) => {
    document.getElementById("log").textContent += `${text}\n`;
};

// Each configuration by its label: its devices (or null where it is not available here), its
// cases, and what it runs on.
const SWEEPS = {
    "webgpu": {
        "open": openDevices,
        "cases": webgpuCases,
        "renderer": async () => {
            const info = (await navigator.gpu.requestAdapter())?.info ?? {};
            return [info.vendor, info.architecture, info.description].filter(Boolean).join(" ") || "an adapter";
        }
    },
    ...Object.fromEntries(CONFIGURATIONS.map((configuration) => [configuration.label, {
        "open": () => openWebGL(configuration),
        "cases": webglCases,
        "renderer": async () => (probeContext(configuration.backend === "webgl2" ? 2 : 1).software ? "software" : "hardware")
    }]))
};

async function main() {
    const results = [];
    const ran = {};
    for (const label of new URL(document.URL).searchParams.get("on").split(",")) {
        const sweep = SWEEPS[label];
        const devices = await sweep.open();
        if (!devices) {
            results.push({ "name": `${label}: the sweep`, "ok": true, "skipped": `${label} is not available in this browser` });
            continue;
        }
        ran[label] = await sweep.renderer();
        for (const { name, run } of sweep.cases) {
            const named = `${label}: ${name}`;
            try {
                await run(devices);
                results.push({ "name": named, "ok": true, "skipped": null });
                log(`ok: ${named}`);
            } catch (error) {
                // WebKit's stack holds no message: both.
                results.push({ "name": named, "ok": false, "error": `${error}\n${error?.stack ?? ""}` });
                log(`FAILED: ${named}: ${error?.message}`);
            }
        }
        devices.close();
    }
    return { results, ran };
}

window.outcome = main().catch((error) => ({ "error": String(error?.stack ?? error) }));
