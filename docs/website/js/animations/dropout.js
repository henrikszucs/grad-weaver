// Dropout ("Regularization"): in every training step, other units of the two hidden layers are
// dropped with their connections; in a prediction, every unit is there.

import { circle, line, randomFrom, stepAt, text } from "./draw.js";

const TRAINING = 7;
const LAYERS = [2, 5, 5, 1];
const DROPPED = 2;
const X = (layer) => 100 + 100 * layer;
const Y = (layer, unit) => 115 + 42 * (unit - (LAYERS[layer] - 1) / 2);

// Per training step and hidden layer, the units that are dropped: others than in the step before.
const random = randomFrom(4);
const CHOICES = [];
for (let step = 0; step < TRAINING; step++) {
    CHOICES.push([1, 2].map((layer) => {
        for (;;) {
            const units = [0, 1, 2, 3, 4].map((unit) => [random(), unit]).sort((a, b) => a[0] - b[0]).slice(0, DROPPED).map(([, unit]) => unit).sort();
            if (String(units) !== String(CHOICES[step - 1]?.[layer - 1])) {
                return units;
            }
        }
    }));
}

export default {
    "seconds": 12,
    "steps": TRAINING,
    frame(t) {
        const { step } = stepAt(t, TRAINING);
        const predicting = step === TRAINING;
        const gone = (layer, unit) => !predicting && (CHOICES[step][layer - 1]?.includes(unit) ?? false);
        let edges = "";
        let units = "";
        LAYERS.forEach((count, layer) => {
            for (let unit = 0; unit < count; unit++) {
                const [x, y] = [X(layer), Y(layer, unit)];
                for (let to = 0; to < (LAYERS[layer + 1] ?? 0); to++) {
                    if (!gone(layer, unit) && !gone(layer + 1, to)) {
                        edges += line("edge", x, y, X(layer + 1), Y(layer + 1, to));
                    }
                }
                const hidden = layer === 1 || layer === 2;
                units += gone(layer, unit)
                    ? circle("node", x, y, 13, { "stroke-dasharray": "3 3" }) + line("miss", x - 7, y - 7, x + 7, y + 7) + line("miss", x - 7, y + 7, x + 7, y - 7)
                    : circle(hidden ? "node-accent" : "node", x, y, 13);
            }
        });
        const names = CHOICES[step]?.map((dropped) => dropped.map((unit) => unit + 1).join(" and "));
        return {
            "picture": edges + units + text(predicting ? "a prediction" : `training step ${step + 1}`, 250, 250),
            "text": predicting
                ? "In a prediction nothing is dropped: all units answer together."
                : `This step drops units ${names[0]} of the first hidden layer and ${names[1]} of the second, counted from the top. The others are multiplied by 1 / (1 − 0.4) = 1.67.`
        };
    }
};
