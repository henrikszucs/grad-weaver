// What the demos that show a network while it learns share (fit-line.js, builder.js): the buttons
// that play, pause and step the training; the chart of the loss; the two colours of values below
// and above 0; and a surface that a mouse, a finger or the keyboard points at.

/** The buttons of a training: start again, play or pause, one step. */
export const PLAYER = `<nav class="wrap demo-controls live-player">
    <button class="border" data-again><i>replay</i><span>Start again</span></button>
    <button data-play><i>play_arrow</i><span>Play</span></button>
    <button class="border" data-step><i>skip_next</i><span>One step</span></button>
</nav>`;

/**
 * Runs a training as the buttons of PLAYER in `body` say. `tick()` trains one step, and
 * `pace()` gives the least time between two steps in ms; `failed(error)` is told what went wrong.
 * Work on the model never overlaps: run(work) waits for what runs, then does `work`. A page in the
 * background gets no frames, so its training rests. Returns { run, play, pause, close }.
 */
export function startPlayer(body, { tick, pace, failed }) {
    const button = body.querySelector("[data-play]");
    let chain = Promise.resolve();
    let playing = null;
    let closed = false;

    function mark() {
        button.querySelector("i").textContent = playing === null ? "play_arrow" : "pause";
        button.querySelector("span").textContent = playing === null ? "Play" : "Pause";
    }

    function pause() {
        playing = null;
        mark();
    }

    function run(work) {
        const done = chain.then(() => closed ? undefined : work()).catch((error) => {
            pause();
            if (!closed) {
                failed(error);
            }
        });
        chain = done;
        return done;
    }

    async function play() {
        const mine = {};
        playing = mine;
        mark();
        while (playing === mine && !closed) {
            const next = performance.now() + pace();
            // Paused or closed while it waited for its turn: no step more.
            await run(() => playing === mine ? tick() : undefined);
            do {
                await new Promise((resolve) => requestAnimationFrame(resolve));
            } while (playing === mine && performance.now() < next);
        }
    }

    button.addEventListener("click", () => {
        if (playing === null) {
            play();
        } else {
            pause();
        }
    });
    body.querySelector("[data-step]").addEventListener("click", () => {
        pause();
        run(tick);
    });
    return {
        run,
        play,
        pause,
        // Resolves once the step that runs is over.
        "close": () => {
            closed = true;
            playing = null;
            return chain;
        }
    };
}

const [WIDTH, HEIGHT, LEFT, TOP, BOTTOM] = [320, 130, 38, 8, 18];
// The most points a line of the chart has; a longer training keeps every second of them.
const POINTS = 400;

/**
 * The chart of one or more losses over a training, drawn into the <svg> `chart`: `lines` names
 * their CSS classes. Returns { clear(), add(step, values), draw() }.
 */
export function lossChart(chart, lines) {
    let history = [];
    let every = 1;
    chart.setAttribute("viewBox", `0 0 ${WIDTH} ${HEIGHT}`);

    function draw() {
        const values = history.flatMap(([, losses]) => losses).filter(Number.isFinite);
        const top = Math.max(...values, 1e-3);
        const last = Math.max(history.at(-1)?.[0] ?? 0, 1);
        const x = (step) => LEFT + step / last * (WIDTH - LEFT - 6);
        const y = (loss) => TOP + (1 - loss / top) * (HEIGHT - TOP - BOTTOM);
        const text = (words, at, height, anchor) => `<text x="${at}" y="${height}" text-anchor="${anchor}">${words}</text>`;
        chart.innerHTML = `<path class="axis" d="M${LEFT},${TOP}V${HEIGHT - BOTTOM}H${WIDTH - 6}"/>`
            + text(top.toPrecision(2), LEFT - 4, TOP + 8, "end") + text("0", LEFT - 4, HEIGHT - BOTTOM, "end")
            + text("0", LEFT, HEIGHT - 4, "middle") + text(last, WIDTH - 6, HEIGHT - 4, "end")
            + lines.map((name, index) => {
                const points = history.filter(([, losses]) => Number.isFinite(losses[index]));
                return `<polyline class="${name}" points="${points.map(([step, losses]) => `${x(step).toFixed(1)},${y(losses[index]).toFixed(1)}`).join(" ")}"/>`;
            }).join("");
    }

    return {
        draw,
        "clear": () => {
            history = [];
            every = 1;
        },
        "add": (step, losses) => {
            if (step % every !== 0) {
                return;
            }
            // A step told again, after other points say, takes the place of what it had.
            if (history.at(-1)?.[0] === step) {
                history.pop();
            }
            history.push([step, losses]);
            if (history.length > POINTS) {
                every *= 2;
                history = history.filter(([at]) => at % every === 0);
            }
        }
    };
}

/** A CSS colour as [red, green, blue], each from 0 to 255. */
function rgb(color) {
    const context = document.createElement("canvas").getContext("2d");
    context.fillStyle = color;
    return [1, 3, 5].map((at) => parseInt(context.fillStyle.slice(at, at + 2), 16));
}

/**
 * The colours of the values from -1 to 1, as the page's mode has them: --live-low, --live-middle
 * and --live-high of `element`. Returns 256 of them, three bytes each, from the lowest to the
 * highest.
 */
export function colorsOf(element) {
    const style = getComputedStyle(element);
    const [low, middle, high] = ["low", "middle", "high"].map((name) => rgb(style.getPropertyValue(`--live-${name}`).trim()));
    const colors = new Uint8ClampedArray(3 * 256);
    for (let i = 0; i < 256; i++) {
        const value = i / 127.5 - 1;
        const end = value < 0 ? low : high;
        colors.set(middle.map((part, channel) => part + Math.abs(value) * (end[channel] - part)), 3 * i);
    }
    return colors;
}

/** The place among 256 colours of a value from -1 to 1; one outside gets the nearest end. */
export const placeOfValue = (value) => Math.round(127.5 * (Math.min(1, Math.max(-1, value)) + 1));

/**
 * Calls `changed()` whenever the page's mode or colour changes. Returns what stops it.
 */
export function onAppearance(changed) {
    const observer = new globalThis.MutationObserver(changed);
    observer.observe(document.body, { "attributes": true, "attributeFilter": ["class", "style"] });
    return () => observer.disconnect();
}

/**
 * Lets one point at places of `surface`, given as fractions of its width and height: by moving
 * over it (`move`), pressing it (`press`), moving on while pressed (`drag`) and letting go
 * (`release`), or with the arrow keys and Enter. `leave()` is called when nothing points at it.
 */
export function pointing(surface, { move = () => {}, press = () => {}, drag = () => {}, release = () => {}, leave = () => {} }) {
    let keys = [0.5, 0.5];
    const place = (event) => {
        const box = surface.getBoundingClientRect();
        return [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height].map((part) => Math.min(1, Math.max(0, part)));
    };
    surface.tabIndex = 0;
    surface.addEventListener("pointerdown", (event) => {
        if (event.button === 0) {
            surface.setPointerCapture(event.pointerId);
            keys = place(event);
            press(keys);
        }
    });
    surface.addEventListener("pointermove", (event) => (surface.hasPointerCapture(event.pointerId) ? drag : move)(place(event)));
    surface.addEventListener("pointerup", release);
    surface.addEventListener("pointercancel", release);
    // A finger lifted leaves too, but what it pointed at stays shown until another place is.
    surface.addEventListener("pointerleave", (event) => {
        if (event.pointerType !== "touch") {
            leave();
        }
    });
    surface.addEventListener("blur", leave);
    surface.addEventListener("keydown", (event) => {
        const way = { "ArrowLeft": [-1, 0], "ArrowRight": [1, 0], "ArrowUp": [0, -1], "ArrowDown": [0, 1] }[event.key];
        if (way !== undefined) {
            keys = keys.map((part, axis) => Math.min(1, Math.max(0, part + way[axis] / 24)));
            move(keys);
        } else if (event.key === "Enter" || event.key === " ") {
            press(keys);
            release();
        } else {
            return;
        }
        event.preventDefault();
    });
}
