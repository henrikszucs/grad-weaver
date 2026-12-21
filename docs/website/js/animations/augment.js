// One square, many pictures ("Study the mistakes"): it moves, grows, turns and gets noisy, and the
// right answer stays the same. 16 x 16 pixels, as in the project.

import { between, eased, label, mix, number, randomFrom, rect, text } from "./draw.js";

const [SIZE, PIXEL, LEFT, TOP] = [16, 14, 30, 24];
const random = randomFrom(3);
const NOISE = Array.from({ "length": SIZE * SIZE }, random);
const FRAME = rect("edge", LEFT, TOP, SIZE * PIXEL, SIZE * PIXEL);
const CHANGES = [["moved", "It moves: every pixel changes, and it is still a square."], ["larger", "It grows, as if it came nearer."], ["turned", "It turns. A network that never saw a turned square would not know it."], ["noisy", "Noise is added, as in a photo taken in the dark."]];

export default {
    "seconds": 14,
    "steps": CHANGES.length,
    frame(t) {
        const parts = CHANGES.map((_, index) => eased(between(t * CHANGES.length, index, index + 0.85)));
        const [moved, larger, turned, noisy] = parts;
        const [middleX, middleY, radius, angle] = [mix(4.5, 7.5, moved), mix(5, 7.8, moved), mix(3, 5, larger), mix(0, 0.6, turned)];
        const pixels = NOISE.map((noise, index) => {
            const [x, y] = [(index % SIZE - middleX) / radius, (Math.floor(index / SIZE) - middleY) / radius];
            const inside = Math.abs(x * Math.cos(angle) + y * Math.sin(angle)) <= 0.85 && Math.abs(y * Math.cos(angle) - x * Math.sin(angle)) <= 0.85;
            const light = (inside ? 0.7 : 0) + noisy * 0.3 * noise;
            return light < 0.02 ? "" : rect("dot", LEFT + index % SIZE * PIXEL, TOP + Math.floor(index / SIZE) * PIXEL, PIXEL, PIXEL, { "fill-opacity": light });
        }).join("");
        const list = CHANGES.map(([name], index) => {
            const on = parts[index] > 0;
            return rect(on ? "node-accent" : "node", 310, 40 + 38 * index, 170, 30, { "rx": 6 }) + text(on ? `${name}: ${number(100 * parts[index])} %` : name, 395, 59.5 + 38 * index, "middle", on ? "on-accent" : "");
        }).join("");
        const now = Math.min(Math.floor(t * CHANGES.length), CHANGES.length - 1);
        let told = CHANGES[now][1];
        if (t === 0 || t === 1) {
            told = t === 0 ? "One picture of a square. From it, a program can make as many as it likes." : "To a computer these are other numbers in almost every pixel. The right answer is still the same: a square.";
        }
        return { "picture": label("the picture", LEFT + SIZE * PIXEL / 2, 16) + pixels + FRAME + label("what changes", 395, 28) + list + text("answer: square", 395, 222, "middle", "title"), "text": told };
    }
};
