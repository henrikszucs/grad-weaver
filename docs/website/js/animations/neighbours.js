// Too complicated, just right, too simple ("Validation in depth"): the lesson's 60 points, and the
// model that averages the k nearest ones, as k grows; under it, its error on points it has seen and
// on new ones, as the lesson's program measures them.

import { circle, label, line, number, polyline, randomFrom, stepAt, text } from "./draw.js";

const random = randomFrom(1);
const POINTS = Array.from({ "length": 60 }, () => {
    const x = random() * 6;
    return { x, "y": Math.sin(x) + (random() - 0.5) * 0.8 };
});
const [LARGEST, PARTS] = [48, 5];

// The answers for k = 1, 2, ... LARGEST at once: the averages of the nearest points so far.
function guesses(training, x) {
    const nearest = [...training].sort((a, b) => Math.abs(a.x - x) - Math.abs(b.x - x));
    let sum = 0;
    return Array.from({ "length": LARGEST }, (_, index) => {
        sum += nearest[index].y;
        return sum / (index + 1);
    });
}
const errors = (training, testing) => {
    const answers = testing.map(({ x }) => guesses(training, x));
    return Array.from({ "length": LARGEST }, (_, k) => testing.reduce((total, { y }, i) => total + (answers[i][k] - y) ** 2, 0) / testing.length);
};
const SEEN = errors(POINTS, POINTS);
const parts = Array.from({ "length": PARTS }, (_, part) => errors(POINTS.filter((_, i) => i % PARTS !== part), POINTS.filter((_, i) => i % PARTS === part)));
const NEW = SEEN.map((_, k) => parts.reduce((total, part) => total + part[k], 0) / PARTS);
const BEST = NEW.indexOf(Math.min(...NEW));

const X = (x) => 20 + x * 80;
const Y = (y) => 95 - y * 55;
const PLACES = Array.from({ "length": 121 }, (_, index) => index / 20);
const ANSWERS = PLACES.map((x) => guesses(POINTS, x));
const CURVES = SEEN.map((_, k) => polyline("line", PLACES.map((x, index) => [X(x), Y(ANSWERS[index][k])])));
const DOTS = POINTS.map(({ x, y }) => circle("dot-2", X(x), Y(y), 3.5)).join("");

const KX = (k) => 40 + k * 460 / (LARGEST - 1);
const EY = (error) => 300 - Math.min(error, 0.6) * 140;
const CHART = line("axis", 40, 300, 500, 300) + line("axis", 40, 212, 40, 300)
    + polyline("line-2", SEEN.map((error, k) => [KX(k), EY(error)])) + polyline("line-3", NEW.map((error, k) => [KX(k), EY(error)]))
    + label("error", 34, 208) + label("k: how many neighbours are averaged", 270, 320);

export default {
    "seconds": 20,
    "steps": LARGEST - 1,
    frame(t) {
        const { step } = stepAt(t, LARGEST - 1);
        const k = step + 1;
        let verdict = "too simple: the line flattens and misses the wave";
        if (step < 2) {
            verdict = "too complicated: the line runs after every single point";
        } else if (step < 22) {
            verdict = "about right: the line follows the wave, not the points";
        }
        return {
            "picture": DOTS + CURVES[step] + text(`k = ${k}`, 500, 22, "end", "title") + CHART
                + line("axis", KX(step), 212, KX(step), 300) + circle("dot-2", KX(step), EY(SEEN[step]), 5) + circle("dot-3", KX(step), EY(NEW[step]), 5),
            "text": `With k = ${k} it is ${verdict}. Error on seen points ${number(SEEN[step], 3)}, on new points ${number(NEW[step], 3)}${step === BEST ? ", the lowest of all" : ""}.`
        };
    }
};
