// Smaller HTML and CSS for the website's build (website.js). Each drops only what a browser does
// not show: HTML its comments and the indentation of its lines (a line break stays, which is
// white space as the indentation was), but in the elements whose text is shown as written or is
// code; CSS its comments and the white space no rule needs.

// The elements whose text is kept as it is: <pre> (the programs and their output), <textarea>,
// and the code of <script> and <style>.
const KEPT = /<(pre|textarea|script|style)\b[^>]*>[\s\S]*?<\/\1>/gi;

// Marks a kept element in the text while the rest is changed; no page holds the character.
const MARK = "\u0000";

/** HTML without comments, indentation and empty lines, but in the elements of KEPT. */
export function minifyHtml(html) {
    const kept = [];
    const marked = html.replace(KEPT, (element) => `${MARK}${kept.push(element) - 1}${MARK}`);
    const lines = marked
        .replace(/<!--[\s\S]*?-->/g, "")
        .split("\n")
        .map((line) => line.trim())
        .filter((line) => line !== "");
    return `${lines.join("\n").replace(new RegExp(`${MARK}(\\d+)${MARK}`, "g"), (_, index) => kept[Number(index)])}\n`;
}

/** CSS without comments, and with white space only where a rule needs it. */
export function minifyCss(css) {
    // The text is read in pieces: strings, which stay as they are, and the code between them,
    // whose comments go (a comment may hold a quote, so the two are found in one pass).
    const pieces = [];
    let code = "";
    for (let i = 0; i < css.length;) {
        if (css.startsWith("/*", i)) {
            const end = css.indexOf("*/", i + 2);
            i = end < 0 ? css.length : end + 2;
            code += " ";
        } else if (css[i] === "\"" || css[i] === "'") {
            let end = i + 1;
            while (end < css.length && css[end] !== css[i]) {
                end += css[end] === "\\" ? 2 : 1;
            }
            pieces.push(squeezed(code), css.slice(i, end + 1));
            code = "";
            i = end + 1;
        } else {
            code += css[i];
            i += 1;
        }
    }
    pieces.push(squeezed(code));
    return `${pieces.join("").trim()}\n`;
}

// Code between strings: one space where there was any, none next to { } ; , > or after a colon
// (a space before one, as in "nav :hover", is a descendant combinator and stays), and no
// semicolon before a closing brace.
function squeezed(code) {
    return code
        .replace(/\s+/g, " ")
        .replace(/ ?([{};,>]) ?/g, "$1")
        .replace(/: /g, ":")
        .replace(/;}/g, "}");
}
