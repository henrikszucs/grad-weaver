// A recurrent layer reads a sequence ("Sequences"): a SimpleRNN of one unit, whose state carries a
// 1 read at the first step on through zeros, and loses a part of it at every step.

import { between, circle, eased, label, line, mix, number, rect, stepAt, text } from "./draw.js";

const INPUTS = [1, 0, 0, 0, 0, 0, 0, 0];
const [W, U] = [1.5, 0.8];
const STATES = [];
INPUTS.forEach((x, step) => STATES.push(Math.tanh(W * x + U * (STATES[step - 1] ?? 0))));

const X = (step) => 58 + 62 * step;
const [BASE, CELLS, TALL] = [110, 128, 80];

export default {
    "seconds": 16,
    "steps": INPUTS.length,
    frame(t) {
        const { step, part } = stepAt(t, INPUTS.length);
        const reading = step < INPUTS.length;
        // A step: the input and the state before come in, then the new state grows.
        const come = eased(between(part, 0, 0.45));
        const grown = eased(between(part, 0.45, 0.85));
        const cells = INPUTS.map((x, index) => {
            const shown = index < step ? 1 : (index === step ? grown : 0);
            const active = reading && index === step;
            return line("edge", X(index), 206, X(index), CELLS + 34) + line("edge", X(index) - 36, CELLS + 17, X(index) - 20, CELLS + 17)
                + rect(active ? "node-accent" : "node", X(index) - 20, CELLS, 40, 34, { "rx": 6 }) + text("cell", X(index), CELLS + 21, "middle", active ? "on-accent" : "")
                + text(String(x), X(index), 222) + label(`step ${index + 1}`, X(index), 240)
                + (shown > 0 ? rect("area", X(index) - 14, BASE - TALL * STATES[index] * shown, 28, TALL * STATES[index] * shown) : "")
                + (shown === 1 ? text(number(STATES[index], 2), X(index), BASE - TALL * STATES[index] - 6) : "");
        }).join("");
        const moving = reading && part > 0 && come < 1
            ? circle("dot-2", X(step), mix(206, CELLS + 34, come), 5) + circle("dot", mix(X(step) - 42, X(step) - 20, come), CELLS + 17, 5)
            : "";
        const before = STATES[step - 1] ?? 0;
        return {
            "picture": label("state after each step", 38, 14, "start") + label("input", 8, 222, "start") + line("axis", 30, BASE, 520, BASE) + cells + moving,
            "text": reading
                ? `Step ${step + 1}: tanh(${W} · ${INPUTS[step]} + ${U} · ${number(before, 2)}) = ${number(STATES[step], 2)}. ${step === 0 ? "The state before the first step is 0." : "The input is 0: what the state holds comes from the step before."}`
                : `After 8 steps, ${number(STATES.at(-1), 2)} is left of what the first step wrote, ${number(STATES[0], 2)}. A simple recurrent layer forgets fast; LSTM and GRU keep it longer.`
        };
    }
};
