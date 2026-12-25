// Smaller HTML and CSS for the website's build (website.js). Each drops only what a browser does
// not show: HTML its comments and the indentation of its lines (a line break stays, which is
// white space as the indentation was), but in the elements whose text is shown as written or is
// code (an attribute's value over several lines loses its lines' indentation too); CSS its
// comments and the white space no rule needs.

// The elements whose text is kept as it is: <pre> (the programs and their output), <textarea>,
// and the code of <script> and <style>.
// Found in one pass with the comments, each where it starts: a comment may name such an element,
// and such an element's code may hold a comment's mark.
const PARTS = /<!--[\s\S]*?-->|<(pre|textarea|script|style)\b[^>]*>[\s\S]*?<\/\1>/gi;

// Marks a kept element in the text while the rest is changed; no page holds the character.
const MARK = "\u0000";

/** HTML without comments, indentation and empty lines, but in the elements of KEPT. */
export function minifyHtml(html) {
    const kept = [];
    const marked = html.replace(PARTS, (part) => (part.startsWith("<!--") ? "" : `${MARK}${kept.push(part) - 1}${MARK}`));
    // Spaces and tabs, not every white space: a no-break space at a line's end is text.
    const lines = marked
        .split("\n")
        .map((line) => line.replace(/^[ \t\r]+|[ \t\r]+$/g, ""))
        .filter((line) => line !== "");
    return `${lines.join("\n").replace(new RegExp(`${MARK}(\\d+)${MARK}`, "g"), (_, index) => kept[Number(index)])}\n`;
}

/** CSS without comments, and with white space only where a rule needs it. */
export function minifyCss(css) {
    // The text is read in pieces: strings and url()s without quotes, which stay as they are, and
    // the code between them, whose comments go (a comment may hold a quote, and a URL a comment's
    // mark, so they are found in one pass).
    const pieces = [];
    let code = "";
    for (let i = 0; i < css.length;) {
        if (css.startsWith("/*", i)) {
            const end = css.indexOf("*/", i + 2);
            i = end < 0 ? css.length : end + 2;
            code += " ";
        } else if (/^url\(\s*[^"'\s)]/i.test(css.slice(i, i + 16)) && css.indexOf(")", i) > 0) {
            const end = css.indexOf(")", i) + 1;
            pieces.push(squeezed(code), css.slice(i, end));
            code = "";
            i = end;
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
