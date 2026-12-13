// ESLint flat config. Enforces the code style described in AGENTS.md.
import stylistic from "@stylistic/eslint-plugin";

// The globals of the platforms the code runs on (browsers, workers, Node.js, Deno), besides
// JavaScript's own, which ESLint knows: the ones the code uses, so that a name used without its
// import is an error.
const PLATFORM = [
    "AbortController", "AbortSignal", "Blob", "Buffer", "DecompressionStream", "ImageData", "MessageChannel", "OffscreenCanvas", "ReadableStream", "TextDecoder", "TextEncoder", "URL", "VideoFrame",
    "WebAssembly", "WebSocket", "Worker", "atob", "btoa", "clearTimeout", "console", "createImageBitmap", "document", "fetch", "navigator", "performance",
    "postMessage", "process", "requestAnimationFrame", "self", "setImmediate", "setTimeout", "structuredClone", "window"
];

// The website's pages and service worker (docs/website/) use these as well: the browser's storage,
// history and media queries, the service worker's caches and clients, beercss's ui(), what the
// demos use to unzip their data, what the home page's drawing moves with, and what the code
// playground hands a lesson's program over with.
const WEBSITE = [
    "Blob", "CSS", "DOMMatrix", "DOMPoint", "DecompressionStream", "Event", "Request", "Response", "addEventListener", "caches",
    "cancelAnimationFrame", "getComputedStyle", "history", "isSecureContext", "localStorage", "location", "matchMedia",
    "removeEventListener", "scrollY", "sessionStorage", "ui"
];

export default [
    {
        // Build output (also the website's copy of it), the Python environments of the optional
        // tests (PyTorch has .js files), and the website's copies of other projects' built files.
        "ignores": ["dist/", "docs/website/lib/", ".venvs/", "docs/website/vendor/"]
    },
    {
        "files": ["docs/website/**/*.js"],
        "languageOptions": {
            "globals": Object.fromEntries(WEBSITE.map((name) => [name, "readonly"]))
        }
    },
    {
        "files": ["**/*.js", "**/*.mjs", "**/*.cjs"],
        "plugins": {
            "@stylistic": stylistic
        },
        "languageOptions": {
            "globals": Object.fromEntries(PLATFORM.map((name) => [name, "readonly"]))
        },
        "rules": {
            // Strings use double quotes, even when they contain double quotes (escape them).
            // Template literals are allowed only when they interpolate or span lines.
            "@stylistic/quotes": ["error", "double", { "avoidEscape": false, "allowTemplateLiterals": "never" }],
            // 4-space indentation; `case` is indented one level inside `switch`.
            "@stylistic/indent": ["error", 4, { "SwitchCase": 1 }],
            // No tabs anywhere, not only in indentation.
            "@stylistic/no-tabs": "error",
            // No variable or import that nothing uses. Arguments may go unused: kernels, layers
            // and callbacks take a fixed list of them.
            "no-unused-vars": ["error", { "args": "none", "caughtErrors": "none" }],
            // No name that is neither imported, declared nor a global above.
            "no-undef": "error"
        }
    }
];
