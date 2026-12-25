// The Python part of npm run dependency: what the report says of Python (the Python that makes
// .venvs/, the NVIDIA GPU, and for each framework whether the tests find a Python with it), and
// making the environments and installing what they lack (only what is missing; where nvidia-smi
// finds an NVIDIA GPU, the CUDA builds unless --cpu, PyTorch's CPU build making way for its CUDA
// build; about 6.5 GB to download, else about 900 MB). Where a framework has no build for the
// Python, pip says so; --python-path then makes its environment again with another.

import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";
import { quiet } from "../facts.js";
import { planPython } from "../plans.js";
import { basePython, baseCandidates, FRAMEWORKS, inspect, nvidiaGpu, pipSteps, VERIFY_ENV } from "./environments.js";
import { findPython, venvPython, VENVS } from "./find.js";

const TITLES = { "pytorch": "PyTorch", "tensorflow": "TensorFlow" };

/**
 * What a run would do for `frameworks`, with options { cpu, python (--python-path) }: { gpu,
 * base (basePython(), looked for only where needed), planned: [{ framework, state, foreign,
 * remake, steps }] }.
 */
function planEnvironments({ frameworks, cpu = false, python = null }) {
    const gpu = cpu ? null : nvidiaGpu();
    let base = null;
    const maker = () => (base ??= basePython(baseCandidates(python)));
    const planned = frameworks.map((framework) => {
        const state = inspect(framework);
        // A checkout that Windows and WSL share may hold the other system's environment, which stays.
        const foreign = state === null && existsSync(path.join(VENVS, framework, process.platform === "win32" ? "bin/python" : "Scripts/python.exe"));
        // An environment is made (again) where it has no Python that runs, or another than --python-path.
        const remake = !foreign && (state === null || (python !== null && maker().python !== null && maker().version !== state.version));
        return { framework, state, foreign, remake, "steps": pipSteps(framework, remake ? null : state, gpu) };
    });
    return { gpu, "base": maker(), planned };
}

// A framework's environment in a few words: its modules' versions, and whether it is a CUDA build.
const holds = (framework, state) => (state === null
    ? "no environment"
    : `${FRAMEWORKS[framework].modules.map((module) => state.found[module] ?? `no ${module}`).join(", ")}${state.cuda ? ", CUDA build" : ""}`);

/** The states of the Python part, for the report (see report.js), on `platform`. */
export function pythonStates(options, platform) {
    const { gpu, base, planned } = planEnvironments(options);
    const states = [{
        "key": "python",
        "part": "python",
        "title": "Python 3.10+ with venv",
        "required": false,
        "there": base.python !== null,
        "detail": base.python !== null ? `${base.python}, Python ${base.version}` : base.problems.join("; "),
        "commands": planPython(platform)
    }, {
        "key": "nvidia",
        "part": "python",
        "title": "NVIDIA GPU",
        "info": true,
        "detail": gpu ? `${gpu}: CUDA builds` : (options.cpu ? "not asked (--cpu): CPU builds" : "none: CPU builds")
    }];
    const wanted = process.env.GRADWEAVER_PYTHON;
    for (const { framework, state, foreign, remake, steps } of planned) {
        const found = findPython(FRAMEWORKS[framework].tests, framework);
        const where = found.python === null ? null : (found.python === venvPython(framework) ? `.venvs/${framework}/` : `${found.python}${wanted ? " (GRADWEAVER_PYTHON)" : ""}`);
        const get = `npm run dependency -- ${framework}${options.cpu ? " --cpu" : ""}${options.python ? ` --python-path ${options.python}` : ""}`;
        const pip = steps.map((step) => `pip ${step.join(" ")}`).join("; ");
        states.push({
            "key": framework,
            "part": "python",
            "title": TITLES[framework],
            "required": false,
            "there": found.python !== null,
            // What a run would still do where the tests find one: a CUDA build in place of a CPU one, say.
            "pending": !foreign && (remake || steps.length > 0),
            "detail": found.python !== null
                ? `${where}${where === `.venvs/${framework}/` ? `: ${holds(framework, state)}` : ""}${!foreign && (remake || steps.length > 0) ? `; npm run dependency would ${remake ? "make .venvs/ again" : pip}` : ""}`
                : (foreign ? `.venvs/${framework}/ is another system's (Windows and WSL sharing a checkout?): delete it` : `no Python imports ${FRAMEWORKS[framework].tests.join(" and ")}`),
            "commands": foreign ? [] : [{ "text": get, "argv": null, "how": "auto", "note": [base.python === null ? "after Python" : null, pip || null].filter(Boolean).join(": ") || null }]
        });
    }
    return states;
}

/**
 * Makes the environments of `frameworks` and installs what they lack, saying what it does; then
 * imports each framework as the tests will. Gives the frameworks that are not ready, with why.
 */
export function setupPython(options) {
    const { gpu, base, planned } = planEnvironments(options);
    if (gpu) {
        console.log(`NVIDIA GPU: ${gpu}, so the CUDA builds (npm run dependency -- --python --cpu for the CPU builds).`);
    }
    if (process.env.GRADWEAVER_PYTHON) {
        console.log(`Note: GRADWEAVER_PYTHON is set, so the tests use ${process.env.GRADWEAVER_PYTHON}, not .venvs/.`);
    }
    const failed = [];
    for (const { framework, state, foreign, remake, steps } of planned) {
        if (foreign) {
            failed.push(`${framework}: .venvs/${framework}/ is the Python environment of another system (a checkout that Windows and WSL share?), which this one cannot use; delete it to make one here, or set GRADWEAVER_PYTHON`);
            continue;
        }
        if (remake && base.python === null) {
            failed.push(`${framework}: no Python 3.10 or newer with venv to make .venvs/${framework}/ with (${base.problems.join("; ")}); install one, or name one with --python-path <path>`);
            continue;
        }
        const folder = path.join(VENVS, framework);
        if (remake) {
            console.log(`Making .venvs/${framework}/ ${state ? "again " : ""}with ${base.python} (Python ${base.version}).`);
            spawnSync(base.python, ["-m", "venv", ...(existsSync(folder) ? ["--clear"] : []), folder], { "stdio": "inherit", "windowsHide": true });
        }
        // Up to the first step that fails: the ones after it build on it.
        for (const step of inspect(framework) === null ? [] : steps) {
            console.log(`> .venvs/${framework}: pip ${step.join(" ")}`);
            const { status } = spawnSync(venvPython(framework), ["-m", "pip", ...step], { "stdio": "inherit", "windowsHide": true, "env": { ...process.env, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PIP_NO_INPUT": "1" } });
            if (status !== 0) {
                failed.push(`${framework}: pip ${step[0]} ended with ${status === null ? "a signal" : `code ${status}`} (pip ${step.join(" ")})`);
                break;
            }
        }
        // Whether the framework imports, as the tests and the comparison will import it.
        const python = venvPython(framework);
        const probe = existsSync(python) ? quiet(python, ["-c", FRAMEWORKS[framework].verify], { "env": VERIFY_ENV, "timeout": 300000 }) : null;
        console.log(`  .venvs/${framework}/: ${probe?.ok ? probe.output : `not ready (${probe ? probe.error : "no environment"})`}`);
        if (!probe?.ok) {
            failed.push(`${framework}: not ready; where pip found no build for this Python, make the environment again with another: npm run dependency -- ${framework} --python-path <path>`);
        }
    }
    return failed;
}
