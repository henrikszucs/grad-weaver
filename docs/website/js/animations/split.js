// A table is mixed and cut in three ("Good habits with data"): 40 rows that were sorted by price
// go to the training, the validation and the test set.

import { between, circle, eased, label, mix, randomFrom, rect, text } from "./draw.js";

const COUNT = 40;
const random = randomFrom(4);
// The place of each row after mixing: a list of places, shuffled.
const MIXED = Array.from({ "length": COUNT }, (_, index) => index);
for (let i = COUNT - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [MIXED[i], MIXED[j]] = [MIXED[j], MIXED[i]];
}
const inLine = (place) => [32 + (place % 20) * 24, 44 + Math.floor(place / 20) * 26];
// The first 28 places are for training, 6 for validation, 6 for the test.
const SETS = [["training", 28, 10, 7], ["validation", 6, 230, 3], ["test", 6, 380, 3]];
function inSet(place) {
    let from = 0;
    for (const [, count, left, columns] of SETS) {
        if (place < from + count) {
            const own = place - from;
            return [left + 22 + (own % columns) * 27, 150 + Math.floor(own / columns) * 24];
        }
        from += count;
    }
    return inLine(place);
}
const BOXES = SETS.map(([name, count, left, columns]) => rect("edge", left, 132, 18 + 27 * columns, 106, { "rx": 8 }) + label(`${name}: ${count}`, left + 9 + 13.5 * columns, 254)).join("");

export default {
    "seconds": 12,
    "steps": 3,
    frame(t) {
        const mixing = eased(between(t, 0.05, 1 / 3));
        const sharing = eased(between(t, 0.4, 0.95));
        const dots = MIXED.map((place, index) => {
            const [x0, y0] = inLine(index);
            const [x1, y1] = inLine(place);
            const [x2, y2] = inSet(place);
            const expensive = index >= COUNT / 2;
            return circle(expensive ? "dot-2" : "dot", mix(mix(x0, x1, mixing), x2, sharing), mix(mix(y0, y1, mixing), y2, sharing), 7);
        }).join("");
        const told = [
            [0, "The rows are sorted: cheap flats first, expensive ones last. Cut like this, the test would hold only expensive flats."],
            [0.05, "First the rows are mixed, so that their order says nothing any more."],
            [0.4, "Then they are shared out: most to training, some to validation, some to the test."],
            [0.95, "Every set has cheap and expensive flats now. The test set stays closed until the very end."]
        ];
        return { "picture": text("40 flats", 20, 22, "start") + BOXES + dots, "text": told.findLast(([from]) => t >= from)[1] };
    }
};
