// The code playground (#/tools/playground): an editor of JavaScript, coloured as the pages' code
// is, and the output of the program it runs. A program runs in a worker of its own
// (playground-worker.js), with "gradweaver" taken from the site's copy of the library (lib/,
// about 0.8 MB, fetched at the first run and kept for offline use). The worker ends when the
// program has run, when Stop is pressed, and when the page is left: whatever the program made
// goes with it. The code is kept in localStorage; a lesson's program opened here (code.js) takes
// its place.

import { highlightJs, PLAYGROUND_PROGRAM } from "../code.js";
import { SNIPPETS } from "./snippets.js";

const KEPT = "gradweaver-playground-code";
const LIBRARY = new URL("lib/gradweaver.mjs", document.baseURI).href;
const WORKER = new URL("./playground-worker.js", import.meta.url);
// The output keeps its last lines: a program that prints without end does not fill the memory.
const LINES = 2000;
// "Run as I type" waits this long after the last key.
const PAUSE = 1000;

const escape = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

const LAYOUT = `<div class="playground">
    <nav class="wrap playground-bar">
        <div class="field border small suffix">
            <select data-example aria-label="Examples">
                <option value="" selected>Start from an example…</option>
                ${SNIPPETS.map(({ title }, index) => `<option value="${index}">${escape(title)}</option>`).join("")}
            </select>
            <i>arrow_drop_down</i>
        </div>
        <div class="max"></div>
        <label class="checkbox"><input type="checkbox" data-auto><span>Run as I type</span></label>
        <button class="border" data-stop hidden><i>stop</i><span>Stop</span></button>
        <button data-run><i>play_arrow</i><span>Run</span></button>
    </nav>
    <div class="playground-editor">
        <pre aria-hidden="true"><code></code></pre>
        <textarea data-code wrap="off" spellcheck="false" autocomplete="off" autocapitalize="off" aria-label="The program" aria-describedby="playground-keys"></textarea>
    </div>
    <nav class="playground-under">
        <span class="small-text" data-status>Ready.</span>
        <div class="max"></div>
        <span class="small-text" id="playground-keys">Ctrl + Enter runs it; Escape, then Tab, leaves the editor.</span>
        <button class="transparent small" data-clear><i>clear_all</i><span>Clear</span></button>
    </nav>
    <pre class="playground-output" data-output aria-live="polite" aria-label="Output"></pre>
</div>`;

// The program to start with: one a lesson opened here, else the one kept, else the first example.
function firstProgram() {
    const opened = sessionStorage.getItem(PLAYGROUND_PROGRAM);
    sessionStorage.removeItem(PLAYGROUND_PROGRAM);
    return opened ?? localStorage.getItem(KEPT) ?? SNIPPETS[0].code;
}

export function mount(body) {
    body.innerHTML = LAYOUT;
    const find = (name) => body.querySelector(`[data-${name}]`);
    const [editor, shownCode, output, status] = [find("code"), body.querySelector(".playground-editor code"), find("output"), find("status")];
    let worker = null;
    let typing = 0;
    let escaped = false;

    const paint = () => {
        // Two more lines than the editor's, for the room its scroll bar takes.
        shownCode.innerHTML = `${highlightJs(editor.value)}\n\n`;
    };
    const show = (program) => {
        editor.value = program;
        paint();
    };
    const print = (text, kind) => {
        const line = document.createElement("span");
        line.className = `out-${kind}`;
        line.textContent = `${text}\n`;
        output.append(line);
        while (output.childElementCount > LINES) {
            output.firstElementChild.remove();
        }
        output.scrollTop = output.scrollHeight;
    };
    const stop = (message) => {
        worker?.terminate();
        worker = null;
        find("stop").hidden = true;
        if (message !== undefined) {
            status.textContent = message;
        }
    };

    function run() {
        stop();
        output.replaceChildren();
        const own = new Worker(WORKER, { "type": "module" });
        worker = own;
        find("stop").hidden = false;
        status.textContent = "Running…";
        own.addEventListener("message", ({ "data": { kind, text } }) => {
            if (own !== worker) {
                return;
            }
            if (kind === "done") {
                stop(`Done in ${text} s.`);
            } else if (kind === "failed") {
                print(text, "error");
                stop("Stopped by the error above.");
            } else {
                print(text, kind);
            }
        });
        own.addEventListener("error", (event) => {
            event.preventDefault();
            if (own === worker) {
                print(event.message || "The program could not be started.", "error");
            }
        });
        own.postMessage({ "code": editor.value, "library": LIBRARY });
    }

    editor.addEventListener("input", () => {
        paint();
        localStorage.setItem(KEPT, editor.value);
        clearTimeout(typing);
        if (find("auto").checked) {
            typing = setTimeout(run, PAUSE);
        }
    });
    editor.addEventListener("scroll", () => {
        const pre = shownCode.parentElement;
        pre.scrollTop = editor.scrollTop;
        pre.scrollLeft = editor.scrollLeft;
    });
    editor.addEventListener("keydown", (event) => {
        if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
            event.preventDefault();
            run();
        } else if (event.key === "Escape") {
            escaped = true;
        } else if (event.key === "Tab" && !escaped && !event.shiftKey) {
            // Tab indents, by four spaces, as an edit that Undo takes back.
            event.preventDefault();
            if (!document.execCommand("insertText", false, "    ")) {
                editor.setRangeText("    ", editor.selectionStart, editor.selectionEnd, "end");
                editor.dispatchEvent(new Event("input"));
            }
        } else {
            escaped = false;
        }
    });
    find("example").addEventListener("change", (event) => {
        const snippet = SNIPPETS[Number(event.target.value)];
        if (snippet) {
            show(snippet.code);
            localStorage.setItem(KEPT, snippet.code);
            status.textContent = `"${snippet.title}": press Run.`;
        }
        event.target.value = "";
    });
    find("run").addEventListener("click", run);
    find("stop").addEventListener("click", () => {
        stop("Stopped.");
        print("Stopped: the program and everything it made were ended.", "note");
    });
    find("clear").addEventListener("click", () => output.replaceChildren());

    show(firstProgram());
    return () => {
        clearTimeout(typing);
        stop();
    };
}
