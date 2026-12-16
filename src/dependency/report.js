// What npm run dependency prints, from the states of the dependencies, and its exit code: the
// dependencies by part, with the command that gets each missing one; then, for each test category
// (tests/categories.js), whether this machine runs it, or what it skips and for what. Pure:
// states in, lines out.
//
// A state is { key, part, title, required, there (true, false or "partly"), detail, commands
// (plans.js), info (a line that is no dependency, such as the NVIDIA GPU) }.

import { PARTS } from "./args.js";

const HOW = {
    "auto": "npm run dependency does this",
    "system": "npm run dependency -- --system runs this",
    "manual": "by hand"
};

const WIDTH = 24;
const pad = (text) => (text.length >= WIDTH ? `${text} ` : text.padEnd(WIDTH));

/** The lines of one dependency: its state, and where it is missing, the commands that get it. */
export function dependencyLines(state) {
    if (state.info) {
        return [`  ${pad(state.title)}${state.detail}`];
    }
    const word = state.there === true ? "" : (state.there === "partly" ? "partly: " : "missing");
    const lines = [`  ${pad(state.title)}${word}${state.detail ? `${word === "missing" ? ": " : ""}${state.detail}` : ""}`];
    for (const step of state.there === true ? [] : state.commands) {
        const label = [HOW[step.how], step.note].filter(Boolean).join("; ");
        lines.push(`  ${pad("")}get it: ${step.text}  (${label})`);
    }
    return lines;
}

/** Every state's lines, under the title of its part. */
export function stateLines(states) {
    const lines = [];
    for (const part of Object.keys(PARTS)) {
        const ofPart = states.filter((state) => state.part === part);
        if (ofPart.length > 0) {
            lines.push(PARTS[part].title, ...ofPart.flatMap(dependencyLines));
        }
    }
    return lines;
}

const missingWhy = (state) => `${state.title} ${state.there === "partly" ? "partly there" : "missing"}${state.detail ? ` (${state.detail})` : ""}`;

/**
 * The needs of the test categories (tests/categories.js), from the states: { need: { there, why,
 * note } } for each need whose dependencies were checked.
 */
export function needsFrom(states) {
    const byKey = Object.fromEntries(states.map((state) => [state.key, state]));
    const needs = {};
    const one = (need, state, note = null) => {
        if (state) {
            needs[need] = { "there": state.there, "why": state.there === true ? null : missingWhy(state), note };
        }
    };
    one("webgpu", byKey.gpu, byKey.gpu?.software ? `on a software adapter (${byKey.gpu.adapter})` : null);
    one("vulkan", byKey.vulkan, byKey.vulkan?.software ? `on a software device (${byKey.vulkan.adapter})` : null);
    one("cuda", byKey.cuda);
    one("python:pytorch", byKey.pytorch);
    one("python:tensorflow", byKey.tensorflow);
    one("datasets", byKey.datasets);
    const browsers = ["chromium", "firefox", "webkit"].map((key) => byKey[key]).filter(Boolean);
    if (browsers.length === 3) {
        const missing = browsers.filter((state) => state.there !== true);
        needs.browsers = {
            "there": missing.length === 0 ? true : (missing.length === 3 ? false : "partly"),
            "why": missing.length === 0 ? null : `${missing.map((state) => state.title).join(" and ")} not there`,
            "note": null
        };
    }
    // npm test builds dist/ for the categories that test it, with the npm packages.
    if (byKey.packages) {
        needs.dist = { "there": byKey.packages.there, "why": byKey.packages.there === true ? null : "no build without the npm packages", "note": null };
    }
    return needs;
}

/**
 * Whether this machine runs each category whose needs are known: { name, runs (true, false or
 * "partly"), text }. Every category needs the npm packages (`packages`: their state, or undefined
 * where they were not checked).
 */
export function categoryStates(categories, needs, packages) {
    // A category of no needs but the npm packages is known only where they were checked.
    const known = categories.filter((category) => category.needs.every((need) => Object.hasOwn(needs, need)) && (packages !== undefined || category.needs.length > 0));
    return known.map(({ name, needs: wanted }) => {
        if (packages !== undefined && packages !== true) {
            return { name, "runs": false, "text": "not before npm install" };
        }
        const states = wanted.map((need) => needs[need]);
        const notes = states.map((state) => (state.there === true ? state.note : null)).filter(Boolean);
        const lacking = states.filter((state) => state.there !== true);
        if (lacking.length === 0) {
            return { name, "runs": true, "text": `runs${notes.length > 0 ? `, ${notes.join(", ")}` : ""}` };
        }
        const none = lacking.some((state) => state.there === false);
        return { name, "runs": none ? false : "partly", "text": `${none ? "skips" : "runs, but skips"} what needs ${lacking.map((state) => state.why).join("; ")}` };
    });
}

/** The lines of the categories' report. */
export function categoryLines(states) {
    if (states.length === 0) {
        return [];
    }
    const width = Math.max(...states.map((state) => state.name.length)) + 2;
    return ["Test categories (npm test <name>)", ...states.map((state) => `  ${state.name.padEnd(width)}${state.text}`)];
}

/**
 * The exit code: 1 where a required dependency is missing, a command that ran failed (`failed`),
 * or, under `strict`, anything is missing.
 */
export function exitCode(states, { strict = false, failed = [] } = {}) {
    const lacking = states.filter((state) => !state.info && state.there !== true);
    return failed.length > 0 || lacking.some((state) => state.required) || (strict && lacking.length > 0) ? 1 : 0;
}

/** The closing lines: whether the development set runs, and what is missing. */
export function summaryLines(states, { failed = [] } = {}) {
    const lacking = states.filter((state) => !state.info && state.there !== true);
    const required = lacking.filter((state) => state.required);
    const lines = [];
    if (failed.length > 0) {
        lines.push(`Failed: ${failed.join("; ")}.`);
    }
    if (required.length > 0) {
        lines.push(`Not ready for the development set (npm test): ${required.map((state) => state.title).join(", ")} missing.`);
    } else if (states.some((state) => state.required)) {
        lines.push("Ready for the development set (npm test).");
    }
    const optional = lacking.filter((state) => !state.required);
    if (optional.length > 0) {
        const hows = new Set(optional.flatMap((state) => state.commands.map((step) => step.how)));
        const what = [
            hows.has("auto") ? "npm run dependency gets what needs no administrator." : null,
            hows.has("system") ? "With --system it also runs the commands above that need one." : null,
            hows.has("manual") ? "The rest is by hand, as above." : null
        ].filter(Boolean);
        lines.push(`Missing or partly there, and optional (what needs them skips itself): ${optional.map((state) => state.title).join(", ")}.${what.length > 0 ? ` ${what.join(" ")}` : ""}`);
    } else if (lacking.length === 0) {
        lines.push("Everything is there.");
    }
    return lines;
}
