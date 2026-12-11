// The code blocks of a page (<pre><code class="language-js">): colours for comments, strings,
// numbers and keywords of JavaScript, Python, shell and HTML, and a button that copies the code;
// a whole program (data-run) also gets one that opens it in the code playground (tools/). A
// program's output (<pre class="output"><code>) is shown as printed, under a label, and has no
// button. The playground's editor colours its code with highlightJs().

import { notify } from "./notify.js";

const KEYWORDS = new Set([
    "async", "await", "break", "case", "catch", "class", "const", "continue", "default", "delete",
    "do", "else", "export", "extends", "false", "finally", "for", "from", "function", "if",
    "import", "in", "instanceof", "let", "new", "null", "of", "return", "static", "super",
    "switch", "this", "throw", "true", "try", "typeof", "undefined", "using", "var", "void",
    "while", "yield"
]);

const PYTHON_KEYWORDS = new Set([
    "and", "as", "async", "await", "break", "class", "continue", "def", "elif", "else", "except",
    "False", "finally", "for", "from", "if", "import", "in", "is", "lambda", "None", "not", "or",
    "pass", "raise", "return", "True", "try", "while", "with", "yield"
]);

// Each language: one pattern whose groups are, in order, the kinds of `classes` (a group that is
// not a kind, as JavaScript's words, is decided by `word`).
const LANGUAGES = {
    "js": {
        "pattern": /(\/\/[^\n]*|\/\*[\s\S]*?\*\/)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*'|`(?:[^`\\]|\\.)*`)|(\b\d[\d_]*(?:\.\d+)?(?:e[+-]?\d+)?\b)|([A-Za-z_$][\w$]*)/g,
        "classes": ["comment", "string", "number"],
        // A word after a dot is a property (model.export), not a keyword.
        "word": (text, before) => (KEYWORDS.has(text) && before !== "." ? "keyword" : null)
    },
    "python": {
        "pattern": /(#[^\n]*)|("(?:[^"\\\n]|\\.)*"|'(?:[^'\\\n]|\\.)*')|(\b\d[\d_]*(?:\.\d+)?(?:e[+-]?\d+)?\b)|([A-Za-z_]\w*)/g,
        "classes": ["comment", "string", "number"],
        // A word after a dot is an attribute (torch.onnx), not a keyword.
        "word": (text, before) => (PYTHON_KEYWORDS.has(text) && before !== "." ? "keyword" : null)
    },
    "sh": {
        // A comment starts a line or follows a space: "#" inside a word is not one.
        "pattern": /((?<!\S)#[^\n]*)|("(?:[^"\\\n]|\\.)*"|'[^'\n]*')/g,
        "classes": ["comment", "string"]
    },
    "html": {
        "pattern": /(<!--[\s\S]*?-->)|("[^"]*")|(<\/?[A-Za-z][\w-]*|\/?>)/g,
        "classes": ["comment", "string", "tag"]
    }
};

const escape = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function highlight(text, language) {
    let html = "";
    let last = 0;
    for (const match of text.matchAll(language.pattern)) {
        const group = match.findIndex((value, index) => index > 0 && value !== undefined);
        const kind = language.classes[group - 1] ?? language.word?.(match[0], text[match.index - 1]) ?? null;
        html += escape(text.slice(last, match.index));
        html += kind === null ? escape(match[0]) : `<span class="token-${kind}">${escape(match[0])}</span>`;
        last = match.index + match[0].length;
    }
    return html + escape(text.slice(last));
}

/** JavaScript as HTML, coloured: the playground's editor shows its code with it. */
export function highlightJs(text) {
    return highlight(text, LANGUAGES.js);
}

// Where a page leaves a program for the playground to open (tools/playground.js).
export const PLAYGROUND_PROGRAM = "gradweaver-playground-program";

async function copy(text) {
    try {
        await navigator.clipboard.writeText(text);
        notify("Copied to the clipboard");
    } catch {
        notify("The browser did not allow copying");
    }
}

/** Colours the code blocks in `root`, and gives each a copy button. */
export function enhanceCode(root) {
    for (const code of root.querySelectorAll("pre > code")) {
        const pre = code.parentElement;
        if (pre.parentElement.classList.contains("code-block")) {
            continue;
        }
        const text = code.textContent.replace(/^\n/, "").replace(/\n$/, "");
        const language = LANGUAGES[/language-(\w+)/.exec(code.className)?.[1]];
        code.innerHTML = language ? highlight(text, language) : escape(text);
        const block = document.createElement("div");
        block.className = "code-block";
        pre.replaceWith(block);
        block.append(pre);
        if (pre.classList.contains("output")) {
            block.classList.add("output");
            pre.setAttribute("aria-label", "Output");
            continue;
        }
        const button = document.createElement("button");
        button.className = "circle transparent small copy";
        button.title = "Copy";
        button.setAttribute("aria-label", "Copy the code");
        button.innerHTML = "<i>content_copy</i>";
        button.addEventListener("click", () => copy(text));
        block.append(button);
        if (code.hasAttribute("data-run")) {
            const open = document.createElement("a");
            open.className = "button circle transparent small playground";
            open.href = "#/tools/playground";
            open.title = "Open in the playground";
            open.setAttribute("aria-label", "Open the program in the code playground");
            open.innerHTML = "<i>play_circle</i>";
            open.addEventListener("click", () => sessionStorage.setItem(PLAYGROUND_PROGRAM, text));
            block.append(open);
        }
    }
}
