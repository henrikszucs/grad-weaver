// The code playground's worker (playground.js): runs one program as a module, with "gradweaver"
// taken from the site's copy of the library, and sends what it prints to the page. The page ends
// the worker to stop the program, when it is done, and when its page is left: whatever the
// program made (models, tensors, a GPU's device) goes with it.

const LIMIT = 50;

const send = (kind, text) => postMessage({ kind, text });

// A value as console.log shows it, in short: a tensor by its shape and dtype, arrays and objects
// to a depth of three and LIMIT items each.
function shown(value, depth = 0, nested = false) {
    if (typeof value === "string") {
        return nested ? JSON.stringify(value) : value;
    }
    if (value === null || typeof value !== "object") {
        return typeof value === "function" ? `[Function ${value.name || "anonymous"}]` : String(value);
    }
    if (value instanceof Error) {
        return describe(value);
    }
    if (Array.isArray(value.shape) && typeof value.dtype === "string" && typeof value.data === "function") {
        return `Tensor [${value.shape.join(", ")}] ${value.dtype}`;
    }
    if (depth >= 3) {
        return Array.isArray(value) ? "[…]" : "{…}";
    }
    const items = (list) => {
        const shownItems = list.slice(0, LIMIT);
        return list.length > LIMIT ? [...shownItems, `… ${list.length - LIMIT} more`] : shownItems;
    };
    if (Array.isArray(value) || ArrayBuffer.isView(value)) {
        const list = items(Array.from(value, (item) => shown(item, depth + 1, true)));
        const name = Array.isArray(value) ? "" : `${Object.prototype.toString.call(value).slice(8, -1)}(${value.length}) `;
        return `${name}[${list.join(", ")}]`;
    }
    if (value instanceof Map) {
        return `Map(${value.size}) {${items([...value].map(([key, item]) => `${shown(key, depth + 1, true)} => ${shown(item, depth + 1, true)}`)).join(", ")}}`;
    }
    if (value instanceof Set) {
        return `Set(${value.size}) {${items([...value].map((item) => shown(item, depth + 1, true))).join(", ")}}`;
    }
    const entries = items(Object.entries(value).map(([key, item]) => `${/^[A-Za-z_$][\w$]*$/.test(key) ? key : JSON.stringify(key)}: ${shown(item, depth + 1, true)}`));
    return entries.length === 0 ? "{}" : `{ ${entries.join(", ")} }`;
}

// An error, with the line of the program where it was thrown if its stack says.
function describe(error) {
    if (!(error instanceof Error)) {
        return `Thrown: ${shown(error, 0, true)}`;
    }
    const line = /blob:[^\s)]*:(\d+):\d+/.exec(error.stack ?? "")?.[1];
    return `${error.name}: ${error.message}${line === undefined ? "" : ` (line ${line})`}`;
}

for (const kind of ["log", "info", "debug", "warn", "error"]) {
    console[kind] = (...values) => send(kind === "warn" || kind === "error" ? kind : "log", values.map((value) => shown(value)).join(" "));
}

addEventListener("unhandledrejection", (event) => {
    event.preventDefault();
    send("error", `Uncaught (in a promise) ${describe(event.reason)}`);
});

// The program's imports: "gradweaver" becomes the library's address; Node's own modules cannot be
// had in a browser, which it says before it runs anything.
const GRADWEAVER = /(\bfrom\s*|\bimport\s*\(\s*)(["'])gradweaver\2/g;
const NODE = /\bfrom\s*["'](node:[\w/]+)["']/;

addEventListener("message", async ({ "data": { code, library } }) => {
    const node = NODE.exec(code)?.[1];
    if (node !== undefined) {
        send("failed", `This program imports "${node}", which only Node.js has: the playground runs it in your browser.`);
        return;
    }
    const url = URL.createObjectURL(new Blob([code.replace(GRADWEAVER, (match, before) => `${before}${JSON.stringify(library)}`)], { "type": "text/javascript" }));
    const started = performance.now();
    try {
        await import(url);
        send("done", ((performance.now() - started) / 1000).toFixed(2));
    } catch (error) {
        send("failed", describe(error));
    } finally {
        URL.revokeObjectURL(url);
    }
}, { "once": true });
