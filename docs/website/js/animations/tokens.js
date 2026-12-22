// From a sentence to an answer ("From words to numbers"): the project's first review is cut into
// words, each word gets its number, each number a list of numbers, and their average is the review.

import { between, eased, label, line, randomFrom, rect, text } from "./draw.js";

const WORDS = [["the", 2], ["music", 3], ["was", 4], ["weak", 5]];
const random = randomFrom(7);
// Made up: in the project, training finds them.
const LISTS = WORDS.map(() => Array.from({ "length": 8 }, () => random() * 2 - 1));
const AVERAGE = LISTS[0].map((_, i) => LISTS.reduce((sum, list) => sum + list[i], 0) / LISTS.length);
const X = (index) => 70 + 126 * index;

// A list of eight numbers as bars, up for more than 0 and down for less.
const bars = (list, x, y, part) => list.map((value, i) => rect(value > 0 ? "dot" : "dot-2", x - 40 + 10 * i, value > 0 ? y - 18 * value * part : y, 8, Math.abs(18 * value * part))).join("") + line("axis", x - 42, y, x + 40, y);

export default {
    "seconds": 14,
    "steps": 4,
    frame(t) {
        const shown = [0, 1, 2, 3].map((index) => eased(between(t * 4, index, index + 0.7)));
        const words = WORDS.map(([word, id], index) => {
            const x = X(index) + (190 + 40 * index - X(index)) * (1 - shown[0]);
            return (shown[0] > 0 ? rect("node", x - 44 * shown[0], 20, 88 * shown[0], 30, { "rx": 6 }) : "") + text(word, x, 39.5)
                + (shown[1] > 0 ? line("edge", x, 50, x, 50 + 24 * shown[1]) : "") + (shown[1] === 1 ? rect("node-accent", x - 22, 74, 44, 28, { "rx": 6 }) + text(id, x, 92.5, "middle", "on-accent") : "")
                + (shown[2] > 0 ? line("edge", x, 102, x, 102 + 16 * shown[2]) + bars(LISTS[index], x, 146, shown[2]) : "")
                + (shown[3] > 0 ? line("edge", x, 168, x + (259 - x) * shown[3], 168 + 30 * shown[3]) : "");
        }).join("");
        const told = [
            [0, "A review is a line of letters. A network cannot calculate with letters."],
            [0.02, "First it is cut into words."],
            [0.25, "Each word gets a number: its place in the list of all words. The number is only a name."],
            [0.5, "Each number is swapped for a list of eight numbers. Training finds them, so that they say something about the word."],
            [0.75, "The average of the lists describes the whole review. From it, one neuron decides: good or bad."]
        ];
        return { "picture": words + (shown[3] === 1 ? bars(AVERAGE, 259, 218, 1) + label("the whole review", 320, 222, "start") : ""), "text": told.findLast(([from]) => t >= from)[1] };
    }
};
