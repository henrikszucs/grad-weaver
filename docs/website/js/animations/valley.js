// Plain gradient descent and momentum in a long, narrow valley ("Optimizers"): a loss that is 100
// times as steep across the valley as along it, the same learning rate for both.

import { circle, clipped, label, mix, number, path, polyline, rect, stepAt, text } from "./draw.js";

const STEPS = 60;
const STEEP = 100;
const RATE = 0.019;
const START = [-10, 1];
const lossOf = ([x, y]) => (x * x + STEEP * y * y) / 2;

function walk(momentum) {
    const places = [START];
    let velocity = [0, 0];
    for (let step = 0; step < STEPS; step++) {
        const [x, y] = places[step];
        velocity = [momentum * velocity[0] - RATE * x, momentum * velocity[1] - RATE * STEEP * y];
        places.push([x + velocity[0], y + velocity[1]]);
    }
    return places;
}

const [LEFT, WIDTH, HEIGHT] = [20, 480, 110];
const X = (x) => LEFT + (x + 11) * 30;
const Y = (y, top) => top + HEIGHT / 2 - 30 * y;
const WALKS = [["gradient descent", 0, "line-2", "dot-2", 24], ["with momentum 0.8", 0.8, "line", "dot", 168]]
    .map(([title, momentum, trace, dot, top]) => ({ title, trace, dot, top, "places": walk(momentum) }));
const MAPS = WALKS.map(({ top }) => [2, 8, 20, 40, 80].map((loss) => {
    const [along, across] = [30 * Math.sqrt(2 * loss), 30 * Math.sqrt(2 * loss / STEEP)];
    const [x, y] = [X(0), Y(0, top)];
    return path("edge", `M${x - along},${y} a${along},${across} 0 1 0 ${2 * along},0 a${along},${across} 0 1 0 ${-2 * along},0`, { "stroke-opacity": 0.5 });
}).join("") + circle("edge", X(0), Y(0, top), 4));

export default {
    "seconds": 12,
    "steps": STEPS,
    frame(t) {
        const { step, part } = stepAt(t, STEPS);
        const picture = WALKS.map(({ title, trace, dot, top, places }, index) => {
            const at = places[step].map((value, axis) => mix(value, (places[step + 1] ?? places[step])[axis], part));
            const walked = [...places.slice(0, step + 1), at].map(([x, y]) => [X(x), Y(y, top)]);
            return text(title, LEFT, top - 7, "start") + label(`loss ${number(lossOf(places[step]), 2)}`, LEFT + WIDTH, top - 7, "end")
                + rect("edge", LEFT, top, WIDTH, HEIGHT)
                + clipped(`animation-valley-${index}`, [LEFT, top, WIDTH, HEIGHT], MAPS[index] + polyline(trace, walked, { "stroke-width": 1.5 }) + circle(dot, ...walked.at(-1), 5));
        }).join("");
        const texts = [
            [0, "The same start twice, high on the side of the valley. The ring is the lowest point."],
            [1, `Step ${step}: both swing from side to side, since the ground is steepest across the valley.`],
            [10, `Step ${step}: along the valley every step points the same way, so momentum builds up speed.`],
            [26, `Step ${step}: momentum has rolled a little past the lowest point and turns back; gradient descent still creeps towards it.`],
            [STEPS, `After ${STEPS} steps, momentum has arrived, and gradient descent still has ${number(-WALKS[0].places[STEPS][0] * 10)}% of the way along the valley to go.`]
        ];
        return { picture, "text": texts.findLast(([from]) => step >= from)[1] };
    }
};
