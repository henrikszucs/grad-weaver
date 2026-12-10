// Softmax while one score changes: the first of the three scores of "Classification" goes from -1
// to 4, and the probabilities of all three classes answer.

import { label, line, mix, number, rect, text } from "./draw.js";

const [FROM, TO, STEPS] = [-1, 4, 50];
const OTHERS = [1, 0.1];
const ZERO = 160;

const bar = (name, x, value, scale, digits) => rect(name, x, ZERO - Math.max(value, 0) * scale, 44, Math.abs(value) * scale)
    + text(number(value, digits), x + 22, ZERO - Math.max(value, 0) * scale - 6);

export default {
    "seconds": 10,
    "steps": STEPS,
    frame(t) {
        const scores = [mix(FROM, TO, t), ...OTHERS];
        const powers = scores.map(Math.exp);
        const sum = powers.reduce((a, b) => a + b, 0);
        const chances = powers.map((power) => power / sum);
        const leader = chances.indexOf(Math.max(...chances));
        const picture = [[30, scores, 32, 1, "scores"], [300, chances, 130, 3, "probabilities"]].map(([left, values, scale, digits, title]) =>
            values.map((value, index) => bar(index === 0 ? "node-accent" : "node", left + 4 + 58 * index, value, scale, digits)
                + label(`class ${index}`, left + 26 + 58 * index, 212)).join("")
            + line("axis", left - 6, ZERO, left + 174, ZERO) + text(title, left + 84, 232)).join("")
            + text("softmax", 247, 100) + line("edge", 218, 112, 274, 112) + line("edge", 268, 108, 274, 112) + line("edge", 268, 116, 274, 112);
        const what = leader === 0
            ? (chances[0] > 0.9 ? "Softmax is almost sure of class 0 now, but the others never reach 0." : "Class 0 leads, and the others shrink though their scores stay the same.")
            : "Class 1 leads: class 0 has the lower score.";
        return { picture, "text": `Score ${number(scores[0], 1)} gives class 0 a probability of ${number(chances[0], 3)}. ${what}` };
    }
};
