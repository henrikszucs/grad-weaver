// Three learning rates on the loss landscape of "How a model learns", seen from above: the paths
// that gradient descent takes from w = 0, b = 0 on the 100 points.

import { circle, clipped, label, mix, number, polyline, rect, stepAt, text } from "./draw.js";
import { descent, lossOf } from "./points.js";

const STEPS = 30;
const RATES = [[0.01, "too small", "line-2", "dot-2"], [0.1, "good", "line", "dot"], [0.75, "too large", "line-3", "dot-3"]]
    .map(([rate, verdict, path, dot], index) => ({ rate, verdict, path, dot, "lines": descent(rate, STEPS), "left": 10 + 180 * index }));
// The lowest point, where a long descent ends; a panel shows w from -1.2 to 5.2, b from -1.5 to 3.5.
const LOWEST = descent(0.3, 200).at(-1);
const [WIDTH, HEIGHT, TOP, SCALE] = [160, 125, 30, 25];
const X = (w, left) => left + (w + 1.2) * SCALE;
const Y = (b) => TOP + (3.5 - b) * SCALE;

// The positions whose loss is `loss`: around the lowest point the landscape is a bowl, so in every
// direction the loss grows with the square of the distance.
function contour(loss, left) {
    const lowest = lossOf(LOWEST);
    return polyline("edge", Array.from({ "length": 61 }, (_, index) => {
        const angle = index * Math.PI / 30;
        const way = [Math.cos(angle), Math.sin(angle)];
        const growth = lossOf([LOWEST[0] + way[0], LOWEST[1] + way[1]]) - lowest;
        const distance = Math.sqrt((loss - lowest) / growth);
        return [X(LOWEST[0] + distance * way[0], left), Y(LOWEST[1] + distance * way[1])];
    }), { "stroke-opacity": 0.5 });
}
const MAPS = RATES.map(({ left }) => [0.5, 2, 4, 8, 14].map((loss) => contour(loss, left)).join("")
    + circle("edge", X(LOWEST[0], left), Y(LOWEST[1]), 4));

export default {
    "seconds": 15,
    "steps": STEPS,
    frame(t) {
        const { step, part } = stepAt(t, STEPS);
        const panels = RATES.map(({ rate, verdict, path, dot, lines, left }, index) => {
            const at = lines[step].map((value, axis) => mix(value, (lines[step + 1] ?? lines[step])[axis], part));
            const walked = [...lines.slice(0, step + 1), at].map(([w, b]) => [X(w, left), Y(b)]);
            return rect("edge", left, TOP, WIDTH, HEIGHT)
                + clipped(`animation-descent-${index}`, [left, TOP, WIDTH, HEIGHT], MAPS[index] + polyline(path, walked) + circle(dot, ...walked.at(-1), 5))
                + text(`${rate}: ${verdict}`, left + WIDTH / 2, 18) + label("w", left + WIDTH - 6, TOP + HEIGHT - 6, "end") + label("b", left + 6, TOP + 14, "start")
                + text(`loss ${number(lossOf(lines[step]), 3)}`, left + WIDTH / 2, TOP + HEIGHT + 20);
        }).join("");
        const texts = [
            [0, "Three times the same start, w = 0 and b = 0. The ovals join positions of equal loss; the ring is the lowest point."],
            [1, `Step ${step}: 0.01 creeps, 0.1 walks down into the bowl, and 0.75 jumps across to its other side.`],
            [12, `Step ${step}: 0.1 has almost arrived. 0.75 lands a little higher with every jump.`],
            [STEPS, `After ${STEPS} steps: 0.01 is still on its way, 0.1 is at the lowest point, and the loss of 0.75 is larger than at the start.`]
        ];
        return { "picture": panels, "text": texts.findLast(([from]) => step >= from)[1] };
    }
};
