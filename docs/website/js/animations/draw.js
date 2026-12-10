// What the lessons' animations are drawn with: SVG elements as text, with the classes of the
// figures (css/learn.css), and the arithmetic of moving between two states.

const short = (value) => String(Number(value.toFixed(2)));
const attributes = (given) => Object.entries(given).map(([name, value]) => ` ${name}="${typeof value === "number" ? short(value) : value}"`).join("");
const element = (tag, name, given) => `<${tag} class="${name}"${attributes(given)}/>`;

export const line = (name, x1, y1, x2, y2, more = {}) => element("line", name, { x1, y1, x2, y2, ...more });
export const rect = (name, x, y, width, height, more = {}) => element("rect", name, { x, y, width, height, ...more });
export const circle = (name, cx, cy, r, more = {}) => element("circle", name, { cx, cy, r, ...more });
export const path = (name, d, more = {}) => element("path", name, { d, ...more });
export const polyline = (name, points, more = {}) => element("polyline", name, { "points": points.map(([x, y]) => `${short(x)},${short(y)}`).join(" "), ...more });

/** A text at (x, y); `anchor`: "start", "middle" or "end". */
export const text = (content, x, y, anchor = "middle", name = "", more = {}) => `<text class="${name}"${attributes({ x, y, "text-anchor": anchor, ...more })}>${content}</text>`;
export const label = (content, x, y, anchor = "middle") => text(content, x, y, anchor, "label");

/** What of `content` is inside a rectangle; `id` is the page's only one of that name. */
export const clipped = (id, [x, y, width, height], content) => `<clipPath id="${id}"><rect x="${x}" y="${y}" width="${width}" height="${height}"/></clipPath><g clip-path="url(#${id})">${content}</g>`;

/** A number as the lessons write it: `digits` after the point, and a real minus sign. */
export function number(value, digits = 0) {
    const written = value.toFixed(digits);
    return Number(written) === 0 ? written.replace("-", "") : written.replace("-", "−");
}

/** How far t is between `from` and `to`: 0 before, 1 after. */
export const between = (t, from, to) => Math.min(Math.max((t - from) / (to - from), 0), 1);
/** The same way, starting and ending gently. */
export const eased = (part) => part * part * (3 - 2 * part);
export const mix = (a, b, part) => a + (b - a) * part;

/** Where t is in `count` steps: { step, part }, the steps done and how far the next one is. */
export function stepAt(t, count) {
    // A bar's position is a little off a whole step (t = 1/3, say): that counts as the step.
    const step = Math.min(Math.floor(t * count + 0.005), count);
    return { step, "part": step === count ? 0 : Math.max(t * count - step, 0) };
}

/** Random numbers from 0 to 1, from a seed: the generator of the lessons' programs. */
export function randomFrom(seed) {
    let state = seed;
    return () => {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}
