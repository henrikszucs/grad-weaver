// Runs a program in a worker of its own (playground-worker.js), with "gradweaver" taken from the
// site's copy of the library (lib/, about 0.8 MB, fetched at the first run and kept for offline
// use): for the code playground (playground.js), and for the programs of the pages, which run in
// their place (code.js).

const LIBRARY = new URL("lib/gradweaver.mjs", document.baseURI).href;
const WORKER = new URL("./playground-worker.js", import.meta.url);

/**
 * Starts `code`. `print(text, kind)` gets each line it prints ("log", "warn" or "error"), and
 * `ended(message)` a sentence once it is over. Returns a function that ends it before that, without
 * a message. The worker ends with the program: whatever the program made goes with it.
 */
export function runProgram(code, { print, ended }) {
    const worker = new Worker(WORKER, { "type": "module" });
    let over = false;
    const stop = () => {
        over = true;
        worker.terminate();
    };
    worker.addEventListener("message", ({ "data": { kind, text } }) => {
        if (over) {
            return;
        }
        if (kind === "done") {
            stop();
            ended(`Done in ${text} s.`);
        } else if (kind === "failed") {
            print(text, "error");
            stop();
            ended("Stopped by the error above.");
        } else {
            print(text, kind);
        }
    });
    worker.addEventListener("error", (event) => {
        event.preventDefault();
        if (!over) {
            print(event.message || "The program could not be started.", "error");
        }
    });
    worker.postMessage({ code, "library": LIBRARY });
    return stop;
}
