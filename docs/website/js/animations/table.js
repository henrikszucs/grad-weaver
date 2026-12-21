// How a text file becomes a table ("Getting data"): the lesson's file, value by value.

import { label, rect, stepAt, text } from "./draw.js";

const ROWS = [["city", "size", "price"], ["Pécs", "40", "160"], ["Győr", "55", "230"], ["Szeged", "70", "250"]];
const VALUES = ROWS.flatMap((row, y) => row.map((value, x) => ({ value, x, y })));
const LETTER = 8.4;
const MONO = { "style": "font-family:var(--code-font);font-size:14px" };
const TOP = (y) => 40 + 38 * y;

// Where a value starts in its line of the file: after the values before it, and their commas.
const startOf = (x, y) => 24 + LETTER * ROWS[y].slice(0, x).reduce((sum, value) => sum + value.length + 1, 0);

export default {
    "seconds": 14,
    "steps": VALUES.length,
    frame(t) {
        const { step } = stepAt(t, VALUES.length);
        const now = step < VALUES.length ? VALUES[step] : null;
        const file = rect("node", 10, 32, 180, 158, { "rx": 8 })
            + (now === null ? "" : rect("node-accent", startOf(now.x, now.y) - 3, TOP(now.y) + 2, LETTER * now.value.length + 6, 24, { "rx": 4 }))
            + ROWS.map((row, y) => row.map((value, x) => text(value + (x < 2 ? "," : ""), startOf(x, y), TOP(y) + 19, "start", now === VALUES[3 * y + x] ? "on-accent" : "", { ...MONO, "textLength": LETTER * (value.length + (x < 2 ? 1 : 0)) })).join("")).join("");
        const table = VALUES.map(({ value, x, y }, index) => rect(index === step ? "node-accent" : "node", 230 + 92 * x, TOP(y) - 4, 92, 38)
            + (index <= step ? text(value, 276 + 92 * x, TOP(y) + 20, "middle", index === step ? "on-accent" : (y === 0 ? "title" : "")) : "")).join("");
        return {
            "picture": label("the file: only text", 100, 22) + label("the table", 368, 22) + file + table,
            "text": now === null
                ? "Done: three flats, each with a city, a size and a price."
                : (now.y === 0
                    ? `The first line holds the names of the columns. Column ${now.x + 1} is "${now.value}".`
                    : `Line ${now.y + 1}: "${now.value}" goes to the column "${ROWS[0][now.x]}". ${now.x < 2 ? "A comma ends it." : "The end of the line ends the row."}`)
        };
    }
};
