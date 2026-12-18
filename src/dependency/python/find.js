// Finds a Python for what runs in PyTorch or TensorFlow: the tests of tests/reference/ and the speed
// comparison (tests/bench/training/compare.mjs), through tests/helpers/python.js, and npm run dependency,
// which says whether the tests will find one. Each framework has an environment of its own in
// .venvs/ (pytorch, tensorflow), which npm run dependency makes (setup.js). The Python is
// GRADWEAVER_PYTHON where it is set; otherwise the first that can import the modules asked for of
// the framework's environment, "python3" and "python" (only "python" on Windows, where "python3"
// may be the Store's placeholder).

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
// A cycle (environments.js imports venvPython): neither module uses the other as it loads.
import { FRAMEWORKS } from "./environments.js";

/** The folder of the Python environments, one per framework. */
export const VENVS = path.resolve(import.meta.dirname, "..", "..", "..", ".venvs");

/** The Python of the environment of `framework` ("pytorch", "tensorflow"). */
export const venvPython = (framework) => path.join(VENVS, framework, process.platform === "win32" ? "Scripts/python.exe" : "bin/python");

/** The Pythons of the system that are tried after a framework's environment. */
export const SYSTEM_PYTHONS = process.platform === "win32" ? ["python"] : ["python3", "python"];

/**
 * The first Python that imports every one of `modules`, looking first in the environment of
 * `framework` (importing torch or tensorflow can take a while the first time, hence the long
 * timeout): `{ python, problem: null }`, or, where there is none, `{ python: null, problem }`,
 * which says what is missing, for a skip message.
 */
export function findPython(modules, framework) {
    const wanted = process.env.GRADWEAVER_PYTHON;
    const own = venvPython(framework);
    const candidates = wanted ? [wanted] : [...(existsSync(own) ? [own] : []), ...SYSTEM_PYTHONS];
    const problems = [];
    for (const python of candidates) {
        const probe = spawnSync(python, ["-c", `import ${modules.join(", ")}`], { "encoding": "utf8", "timeout": 120000, "windowsHide": true });
        if (probe.status === 0) {
            return { python, "problem": null };
        }
        const name = python === own ? `.venvs/${framework}/` : python;
        if (probe.error) {
            problems.push(`${name}: ${probe.error.code === "ENOENT" ? "not found" : probe.error.message}`);
        } else {
            const last = probe.stderr.trim().split(/\r?\n/).at(-1);
            problems.push(`${name}: ${last || `exit code ${probe.status}`}`);
        }
    }
    // npm run dependency installs only its framework's modules: for others, pip in its environment.
    const others = modules.filter((module) => !FRAMEWORKS[framework]?.modules.includes(module));
    const hint = wanted ? " (GRADWEAVER_PYTHON)" : others.length === 0 ? `; npm run dependency -- ${framework} installs them into .venvs/${framework}/` : `; npm run dependency -- ${framework} makes .venvs/${framework}/, and its pip installs ${others.join(" and ")}`;
    return { "python": null, "problem": `no Python with ${modules.join(" and ")} (${problems.join("; ")})${hint}` };
}
