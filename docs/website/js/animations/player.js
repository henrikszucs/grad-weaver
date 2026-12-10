// The player of a lesson's animation (index.js): under the picture of a <figure data-animation>, a
// button that plays and pauses it, a bar that shows how far it is and can be dragged, and a line
// that says what the picture shows at that moment. Nothing moves until the reader plays it or
// moves the bar; taking hold of the bar pauses. On the bar, the arrow keys go a step at a time.

import { ANIMATIONS } from "./index.js";

// The bar's positions from start to end: enough for a smooth drag.
const POSITIONS = 1000;

const CONTROLS = `<div class="player">
    <button class="circle" aria-label="Play" disabled><i>play_arrow</i></button>
    <input type="range" min="0" max="${POSITIONS}" step="1" value="0" aria-label="Progress of the animation" disabled>
</div>
<p class="player-text"></p>`;

// Plays `animation` in a figure with its controls; returns a function that stops it.
function play(figure, animation) {
    const svg = figure.querySelector("svg");
    const button = figure.querySelector(".player > button");
    const bar = figure.querySelector(".player > input");
    const text = figure.querySelector(".player-text");
    let at = 0;
    let request = 0;
    let last = 0;

    function show(t) {
        at = Math.min(Math.max(t, 0), 1);
        const frame = animation.frame(at);
        svg.innerHTML = frame.picture;
        text.textContent = frame.text;
        bar.value = Math.round(at * POSITIONS);
        bar.style.setProperty("--played", `${100 * at}%`);
        bar.setAttribute("aria-valuetext", frame.text);
    }

    function mark() {
        const [icon, label] = request !== 0 ? ["pause", "Pause"] : (at === 1 ? ["replay", "Play again"] : ["play_arrow", "Play"]);
        button.firstElementChild.textContent = icon;
        button.setAttribute("aria-label", label);
    }

    function pause() {
        cancelAnimationFrame(request);
        request = 0;
        mark();
    }

    // A page in the background gets no frames: it goes on where it was, not where it would be.
    function next(now) {
        show(at + Math.min(now - last, 100) / (1000 * animation.seconds));
        last = now;
        if (at === 1) {
            pause();
        } else {
            request = requestAnimationFrame(next);
        }
    }

    button.addEventListener("click", () => {
        if (request !== 0) {
            pause();
            return;
        }
        if (at === 1) {
            show(0);
        }
        last = performance.now();
        request = requestAnimationFrame(next);
        mark();
    });
    bar.addEventListener("pointerdown", pause);
    bar.addEventListener("input", () => {
        show(bar.value / POSITIONS);
        pause();
    });
    bar.addEventListener("keydown", (event) => {
        const way = { "ArrowRight": 1, "ArrowUp": 1, "ArrowLeft": -1, "ArrowDown": -1 }[event.key];
        if (way !== undefined) {
            event.preventDefault();
            // To the next whole step, also from between two.
            const step = at * animation.steps;
            show((way > 0 ? Math.floor(step + 1.001) : Math.ceil(step - 1.001)) / animation.steps);
            pause();
        }
    });
    show(0);
    button.disabled = false;
    bar.disabled = false;
    return () => cancelAnimationFrame(request);
}

/**
 * Gives every animation of a page its controls, and loads it. Returns a function that stops them,
 * for when the page is left.
 */
export function startAnimations(page) {
    const stops = [];
    let left = false;
    for (const figure of page.querySelectorAll("figure[data-animation]")) {
        figure.querySelector("svg").insertAdjacentHTML("afterend", CONTROLS);
        ANIMATIONS[figure.dataset.animation]().then((module) => {
            if (!left) {
                stops.push(play(figure, module.default));
            }
        }).catch(() => {
            figure.querySelector(".player-text").textContent = "This animation could not be loaded. Open the page again to retry.";
        });
    }
    return () => {
        left = true;
        stops.forEach((stop) => stop());
    };
}
