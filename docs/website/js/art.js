// The home page's illustration, moving: its objects (the elements of class "float" in the hero's
// drawing, each with a data-depth) drift away from the mouse pointer or a finger, the more the
// nearer it is to them (to their edge, so that a large one under the pointer goes as far as a
// small one) and the deeper they are, and drift back when it leaves. It is only drawing: the
// listeners are passive and the drawing takes no pointer events, so scrolling, links and buttons
// work as before.

const RADIUS = 130;   // how far from an object's edge the push reaches, in the drawing's units (it is 1200 wide)
const PUSH = 22;      // how far an object under the pointer goes, at depth 1
const EASE = 0.12;    // the share of the way to where it is going that an object goes in a frame (60 a second)

// Starts the movement on a page that has the home page's drawing; returns a function that stops
// it, or null when there is nothing to move.
export function startArt(page) {
    const svg = page.querySelector(".hero svg.art");
    const hero = svg?.closest(".hero");
    const objects = svg ? [...svg.querySelectorAll(".float")] : [];
    if (!hero || objects.length === 0) {
        return null;
    }
    // Each object: its box at rest, in the drawing's units, measured when first needed; where it
    // is, and where it is going (offsets from rest). A float has no transform of its own.
    const floats = objects.map((element) => ({ element, "depth": Number(element.dataset.depth) || 1, "x": 0, "y": 0, "toX": 0, "toY": 0 }));
    let measured = false;
    let frame = 0;
    let last = 0;
    let pointer = null;
    let touched = -Infinity;

    function measure() {
        const root = svg.getScreenCTM()?.inverse();
        for (const float of floats) {
            const box = float.element.getBBox();
            const parent = float.element.parentNode.getScreenCTM();
            const toRoot = root && parent ? root.multiply(parent) : new DOMMatrix();
            const corner = new DOMPoint(box.x, box.y).matrixTransform(toRoot);
            const opposite = new DOMPoint(box.x + box.width, box.y + box.height).matrixTransform(toRoot);
            float.left = Math.min(corner.x, opposite.x);
            float.right = Math.max(corner.x, opposite.x);
            float.top = Math.min(corner.y, opposite.y);
            float.bottom = Math.max(corner.y, opposite.y);
        }
        measured = true;
    }

    function aim(clientX, clientY) {
        pointer = { clientX, clientY };
        const screen = svg.getScreenCTM();
        if (screen === null) {
            return;
        }
        if (!measured) {
            measure();
        }
        const at = new DOMPoint(clientX, clientY).matrixTransform(screen.inverse());
        for (const float of floats) {
            // How far the pointer is from the box (0 inside it), and the way from the pointer to its middle.
            const edge = Math.hypot(Math.max(float.left - at.x, 0, at.x - float.right), Math.max(float.top - at.y, 0, at.y - float.bottom));
            const awayX = (float.left + float.right) / 2 - at.x;
            const awayY = (float.top + float.bottom) / 2 - at.y;
            const away = Math.hypot(awayX, awayY);
            const push = edge < RADIUS ? PUSH * float.depth * (1 - edge / RADIUS) ** 1.5 : 0;
            float.toX = away > 0.5 ? awayX / away * push : 0;
            float.toY = away > 0.5 ? awayY / away * push : -push;
        }
        wake();
    }

    function release() {
        pointer = null;
        for (const float of floats) {
            float.toX = 0;
            float.toY = 0;
        }
        wake();
    }

    function wake() {
        if (frame === 0) {
            last = performance.now();
            frame = requestAnimationFrame(step);
        }
    }

    function step(now) {
        const share = 1 - (1 - EASE) ** (Math.min(now - last, 100) / (1000 / 60));
        last = now;
        let moving = false;
        for (const float of floats) {
            const x = Math.abs(float.toX - float.x) < 0.05 ? float.toX : float.x + (float.toX - float.x) * share;
            const y = Math.abs(float.toY - float.y) < 0.05 ? float.toY : float.y + (float.toY - float.y) * share;
            if (x === float.x && y === float.y) {
                continue;
            }
            float.x = x;
            float.y = y;
            moving = true;
            if (x === 0 && y === 0) {
                float.element.removeAttribute("transform");
            } else {
                float.element.setAttribute("transform", `translate(${x.toFixed(2)} ${y.toFixed(2)})`);
            }
        }
        frame = moving ? requestAnimationFrame(step) : 0;
    }

    // The mouse moves the objects as it moves; a finger, from when it touches until it lifts,
    // scrolling included. The mouse events a browser makes up after a tap are left out: they would
    // keep the objects pushed, with no mouseleave to come.
    function touch(event) {
        touched = event.timeStamp;
        aim(event.touches[0].clientX, event.touches[0].clientY);
    }
    const fromTouch = (event) => event.timeStamp - touched < 1000;
    const listeners = [
        [hero, "mousemove", (event) => !fromTouch(event) && aim(event.clientX, event.clientY)],
        [hero, "mouseleave", (event) => !fromTouch(event) && release()],
        [hero, "touchstart", touch],
        [hero, "touchmove", touch],
        [hero, "touchend", (event) => {
            touched = event.timeStamp;
            if (event.touches.length === 0) {
                release();
            }
        }],
        [hero, "touchcancel", release],
        // The page scrolling under a still pointer moves the drawing, and so the pointer in it.
        [window, "scroll", () => pointer !== null && aim(pointer.clientX, pointer.clientY)],
    ];
    for (const [target, type, listener] of listeners) {
        target.addEventListener(type, listener, { "passive": true });
    }
    return () => {
        cancelAnimationFrame(frame);
        frame = 0;
        for (const [target, type, listener] of listeners) {
            target.removeEventListener(type, listener);
        }
    };
}
