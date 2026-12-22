// Checks that a table goes through ("Filtering and cleaning"): the lesson's eight rows and four
// checks, a row at a time. A row that fails a check is crossed out.

import { label, line, rect, stepAt, text } from "./draw.js";

const ROWS = [[1, 40, 160], [2, "–", 210], [3, 55, 230], [3, 55, 230], [4, 62, 24000], [5, 70, 250], [6, -8, 190], [7, 85, 330]];
const CHECKS = [
    { "name": "Is the size there?", "column": 1, "keeps": ([, size]) => size !== "–", "why": "it has no size" },
    { "name": "Is it the first of its kind?", "column": 0, "keeps": ([id], index) => ROWS.findIndex((row) => row[0] === id) === index, "why": "it is a copy of the row above" },
    { "name": "Is the size possible?", "column": 1, "keeps": ([, size]) => size >= 10 && size <= 500, "why": "no flat has a size below zero" },
    { "name": "Is the price possible?", "column": 2, "keeps": ([, , price]) => price >= 20 && price <= 2000, "why": "24000 is a typing error" }
];
// The check that drops each row, or as many as there are if none does.
const DROPPED = ROWS.map((row, index) => {
    const check = CHECKS.findIndex(({ keeps }) => !keeps(row, index));
    return check === -1 ? CHECKS.length : check;
});
const [LEFT, TOP, HEIGHT] = [20, 34, 25];
const COLUMNS = [["number", 50], ["size", 130], ["price", 210]];

export default {
    "seconds": 24,
    "steps": CHECKS.length * ROWS.length,
    frame(t) {
        const { step } = stepAt(t, CHECKS.length * ROWS.length);
        const done = step === CHECKS.length * ROWS.length;
        const check = Math.floor(step / ROWS.length);
        const at = step % ROWS.length;
        const out = (index) => (DROPPED[index] < check && DROPPED[index] < CHECKS.length) || (!done && DROPPED[index] === check && index <= at);
        const rows = ROWS.map((row, index) => {
            const y = TOP + HEIGHT * index;
            const now = !done && index === at;
            return rect(now ? "node-accent" : "node", LEFT, y, 230, HEIGHT - 3, { "rx": 4, "opacity": out(index) && !now ? 0.4 : 1 })
                + row.map((value, column) => text(String(value).replace("-", "−"), COLUMNS[column][1], y + 16, "middle", now ? "on-accent" : "")).join("")
                + (out(index) ? line("miss", LEFT + 6, y + 11, LEFT + 224, y + 11) : "");
        }).join("");
        const list = CHECKS.map(({ name }, index) => rect(index === check ? "node-accent" : "node", 290, 42 + 46 * index, 210, 32, { "rx": 6 })
            + text(name, 395, 62.5 + 46 * index, "middle", index === check ? "on-accent" : "")).join("");
        const left = ROWS.filter((_, index) => !out(index)).length;
        let told = `All checks are done: ${left} of ${ROWS.length} rows are left, and they can be trusted.`;
        if (!done) {
            const fate = DROPPED[at] < check ? "is already out" : (DROPPED[at] === check ? `is dropped: ${CHECKS[check].why}` : "stays");
            told = `${CHECKS[check].name} Row ${at + 1} ${fate}.`;
        }
        return { "picture": COLUMNS.map(([name, x]) => label(name, x, 24)).join("") + label("checks", 395, 24) + rows + list, "text": told };
    }
};
