// The line demo: place points, and watch the smallest model there is, y = w · x + b, find the
// line through them. GradWeaver trains it, one step of gradient descent at a time on all points
// (a Dense layer of one unit); the page reads w and b back after each step and draws the line, how
// far each point is from it, and the loss.

import { escape } from "../pages.js";
import { bestLine, lineModel, lossOf, putLine, stepOf } from "./fit-line-model.js";
import { library } from "./library.js";
import { lossChart, PLAYER, pointing, startPlayer } from "./live.js";

// The picture shows x from -4 to 4 and y from -3 to 3.
const [RIGHT, UPPER, SCALE] = [4, 3, 60];
const X = (x) => (x + RIGHT) * SCALE;
const Y = (y) => (UPPER - y) * SCALE;
// A point this near to where one presses, in pixels of the picture, is taken hold of.
const NEAR = 14;
// A loss above this has no way back: the steps are too long.
const LOST = 1e6;

const spread = (count, y) => Array.from({ "length": count }, (_, i) => {
    const x = -3.4 + 6.8 * i / (count - 1);
    return [x, y(x, i)];
});
// The same uneven numbers on every visit, from -1 to 1.
const shake = (i) => Math.sin(37.7 * (i + 1) ** 1.3);

const EXAMPLES = {
    "near": { "title": "Points near a line", "points": () => spread(14, (x, i) => 0.6 * x + 0.4 + 0.5 * shake(i)) },
    "odd": { "title": "One odd point", "points": () => [...spread(9, (x) => 0.5 * x - 0.8), [3, -2.8]] },
    "curve": { "title": "Points on a curve", "points": () => spread(15, (x) => 0.4 * x * x - 2.2) },
    "none": { "title": "Empty: place your own", "points": () => [] }
};

const RATES = [0.003, 0.01, 0.03, 0.1, 0.3];

const LAYOUT = `<p>
        Click in the picture to add a point. Drag a point to move it, and click it to take it away.
        Then press <b>Play</b>. The learning rate says how long each step is.
    </p>
    <nav class="wrap demo-controls">
        <div class="field label suffix border small">
            <select data-example>${Object.entries(EXAMPLES).map(([name, { title }]) => `<option value="${name}">${escape(title)}</option>`).join("")}</select>
            <label>Points</label><i>arrow_drop_down</i>
        </div>
        <div class="field label suffix border small">
            <select data-rate>${RATES.map((rate) => `<option${rate === 0.03 ? " selected" : ""}>${rate}</option>`).join("")}</select>
            <label>Learning rate</label><i>arrow_drop_down</i>
        </div>
    </nav>
    ${PLAYER}
    <div class="grid live-line">
        <div class="s12 l8">
            <svg class="live-plot" viewBox="0 0 ${X(RIGHT)} ${Y(-UPPER)}" role="application"
                aria-label="The points and the line. The arrow keys move a mark, and Enter adds or removes a point there."></svg>
        </div>
        <div class="s12 l4">
            <p class="live-formula" data-formula></p>
            <p data-loss></p>
            <h2 class="h6 small">The loss, step by step</h2>
            <svg class="live-chart" role="img" aria-label="The loss after each step"></svg>
        </div>
    </div>
    <p class="note"><i>info</i><span data-note aria-live="polite">Loading GradWeaver…</span></p>
    <div class="try-it">
        <p><strong>Try it</strong></p>
        <ul>
            <li>Take "One odd point" and press Play. The one point far away pulls the whole line towards it. Drag it back to the others, and the line follows.</li>
            <li>Take "Points on a curve". The line does its best, but a straight line cannot bend. For that you need a <a class="link" href="#/demos/network">network</a>.</li>
            <li>Set the learning rate to 0.3 and start again. The steps are too long: the line swings more and more, and is lost.</li>
        </ul>
    </div>
    <p>The lesson <a class="link" href="#/learn/first-model">A first model</a> explains what happens here, and <a class="link" href="#/learn/learning">How a model learns</a> how the steps are found.</p>`;

const signed = (value) => `${value < 0 ? "−" : "+"} ${Math.abs(value).toFixed(2)}`;
const plain = (value) => value.toFixed(2).replace("-", "−");

export function mount(body) {
    body.innerHTML = LAYOUT;
    const find = (key) => body.querySelector(`[data-${key}]`);
    const plot = body.querySelector(".live-plot");
    const chart = lossChart(body.querySelector(".live-chart"), ["line"]);
    const state = { "points": EXAMPLES.near.points(), "line": { "w": -0.8, "b": 1.5 }, "step": 0, "model": null, "gw": null, "held": null, "mark": null };
    const say = (text) => {
        find("note").textContent = text;
    };

    function draw() {
        const { points, line, mark } = state;
        const at = ([x, y]) => `cx="${X(x)}" cy="${Y(y)}"`;
        const axes = `<path class="grid-line" d="${[-3, -2, -1, 1, 2, 3].map((x) => `M${X(x)},0V${Y(-UPPER)}`).join("")}${[-2, -1, 1, 2].map((y) => `M0,${Y(y)}H${X(RIGHT)}`).join("")}"/>`
            + `<path class="axis" d="M0,${Y(0)}H${X(RIGHT)}M${X(0)},0V${Y(-UPPER)}"/>`
            + `<text x="${X(RIGHT) - 6}" y="${Y(0) - 6}" text-anchor="end">x</text><text x="${X(0) + 6}" y="14">y</text>`;
        const misses = points.map(([x, y]) => `<line class="miss" x1="${X(x)}" x2="${X(x)}" y1="${Y(y)}" y2="${Y(line.w * x + line.b)}"/>`).join("");
        const ends = [-RIGHT, RIGHT].map((x) => Y(line.w * x + line.b));
        plot.innerHTML = axes + misses
            + `<line class="line" x1="0" x2="${X(RIGHT)}" y1="${ends[0]}" y2="${ends[1]}"/>`
            + points.map((point) => `<circle class="dot" ${at(point)} r="6"/>`).join("")
            + (mark === null ? "" : `<circle class="mark" ${at(mark)} r="10"/>`);
        find("formula").textContent = `y = ${plain(line.w)} · x ${signed(line.b)}`;
        const best = points.length > 0 ? bestLine(points) : null;
        find("loss").innerHTML = points.length === 0 ? "No points yet." : `Step ${state.step} · loss <b>${lossOf(points, line).toFixed(3)}</b>`
            + (best === null ? "" : `<br>The best line there is has a loss of ${Math.abs(lossOf(points, best)).toFixed(3)}.`);
        chart.draw();
    }

    function note() {
        const { points, line, step } = state;
        const best = points.length > 1 ? bestLine(points) : null;
        if (points.length < 2) {
            say("Place at least two points, then press Play.");
        } else if (step === 0) {
            say("The line starts anywhere. The dashed lines show how far each point is from it.");
        } else if (best !== null && lossOf(points, line) - lossOf(points, best) < 0.0005) {
            say("The line has arrived: there is no better one for these points. Move a point, and it follows.");
        } else {
            say("Each step turns and moves the line a little, so that the loss gets smaller.");
        }
    }

    function changed() {
        note();
        draw();
    }

    async function restart() {
        // A new line anywhere, not too steep: the first one is always the same.
        state.line = { "w": 2.4 * Math.random() - 1.2, "b": 4 * Math.random() - 2 };
        state.step = 0;
        chart.clear();
        await putLine(state.gw, state.model, state.line);
        if (state.points.length > 0) {
            chart.add(0, [lossOf(state.points, state.line)]);
        }
        changed();
    }

    const player = startPlayer(body, {
        "pace": () => 70,
        "failed": (error) => say(`The training stopped: ${error.message}`),
        "tick": async () => {
            const points = [...state.points];
            if (points.length < 2) {
                player.pause();
                note();
                return;
            }
            const line = await stepOf(state.gw, state.model, points);
            const loss = lossOf(points, line);
            if (!(loss < LOST)) {
                player.pause();
                await restart();
                say("The steps were too long: each one jumped over the best line and landed further away. Choose a smaller learning rate. The line is back at a new start.");
                return;
            }
            state.line = line;
            state.step++;
            chart.add(state.step, [loss]);
            changed();
        }
    });

    const valueAt = ([across, down]) => [(2 * across - 1) * RIGHT, (1 - 2 * down) * UPPER];
    const nearest = ([x, y]) => state.points.findIndex((point) => Math.hypot(X(point[0]) - X(x), Y(point[1]) - Y(y)) < NEAR);
    pointing(plot, {
        "press": (place) => {
            const value = valueAt(place);
            const index = nearest(value);
            state.held = { "point": index < 0 ? value : state.points[index], "added": index < 0, "moved": false };
            if (index < 0) {
                state.points.push(value);
            }
            changed();
        },
        "drag": (place) => {
            const { held } = state;
            const [x, y] = valueAt(place);
            if (held !== null && (held.moved || Math.hypot(X(x) - X(held.point[0]), Y(y) - Y(held.point[1])) > 5)) {
                held.moved = true;
                held.point.splice(0, 2, x, y);
                changed();
            }
        },
        "release": () => {
            const { held } = state;
            state.held = null;
            if (held !== null && !held.added && !held.moved) {
                state.points = state.points.filter((point) => point !== held.point);
                changed();
            }
        },
        "move": (place) => {
            // The keyboard's mark: a mouse has its pointer.
            if (plot.matches(":focus-visible")) {
                state.mark = valueAt(place);
                draw();
            }
        },
        "leave": () => {
            state.mark = null;
            draw();
        }
    });
    find("example").addEventListener("change", () => {
        state.points = EXAMPLES[find("example").value].points();
        player.run(restart);
    });
    find("again").addEventListener("click", () => player.run(restart));

    draw();
    player.run(async () => {
        const { gw, resource } = await library("wasm");
        state.gw = gw;
        state.model = await lineModel(gw, resource, () => Number(find("rate").value));
        await putLine(gw, state.model, state.line);
        chart.add(0, [lossOf(state.points, state.line)]);
        changed();
    });

    return async () => {
        await player.close();
        await state.model?.dispose();
    };
}
