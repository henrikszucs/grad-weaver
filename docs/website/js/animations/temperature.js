// The temperature ("Writing text"): the chances of the next word after "the cat sat on the", from a
// low temperature to a high one. The scores are made up; the chances are calculated from them.

import { label, number, rect, stepAt, text } from "./draw.js";

const WORDS = [["mat", 3], ["log", 2.2], ["sofa", 1.6], ["dog", 0.4], ["of", -1]];
const STEPS = 28;

export default {
    "seconds": 14,
    "steps": STEPS,
    frame(t) {
        const { step, part } = stepAt(t, STEPS);
        const temperature = 0.2 + 0.1 * (step + part);
        const powers = WORDS.map(([, score]) => Math.exp((score - WORDS[0][1]) / temperature));
        const total = powers.reduce((a, b) => a + b, 0);
        const chances = powers.map((power) => power / total);
        const rows = WORDS.map(([word], index) => {
            const y = 52 + 34 * index;
            return text(word, 78, y + 16, "end") + rect("node", 90, y, 340, 24) + rect("dot", 90, y, 340 * chances[index], 24) + text(`${number(100 * chances[index], 1)} %`, 442, y + 16, "start");
        }).join("");
        let told = "wild: every word has a chance, also one that makes no sense";
        if (temperature < 0.6) {
            told = "careful: nearly always the likeliest word, so the text repeats itself";
        } else if (temperature < 1.5) {
            told = "in between: likely words most of the time, and now and then a surprise";
        }
        return { "picture": label("the cat sat on the …", 90, 22, "start") + text(`temperature ${number(temperature, 1)}`, 500, 22, "end", "title") + rows, "text": `Temperature ${number(temperature, 1)} is ${told}.` };
    }
};
