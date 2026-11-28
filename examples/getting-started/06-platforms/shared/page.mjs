// What the browser and Electron examples share: a log on the page, and drawing the map that
// trainCircle() returns. Plain DOM code; nothing here is specific to GradWeaver.

// Adds a line to the page's log (an element with id "log"), and to the console.
export function log(text) {
    console.log(text);
    const element = document.querySelector("#log");
    if (element) {
        element.textContent += `${text}\n`;
    }
}

// Draws the network's map on a canvas: blue where it says "inside", grey where it says
// "outside", and the true circle as a line.
export function drawMap(canvas, map) {
    const context = canvas.getContext("2d");
    const size = canvas.width / map.length;
    map.forEach((row, y) => row.forEach((value, x) => {
        const inside = Math.min(1, Math.max(0, value));
        const shade = (from, to) => Math.round(from + (to - from) * inside);
        context.fillStyle = `rgb(${shade(225, 40)}, ${shade(228, 110)}, ${shade(232, 220)})`;
        context.fillRect(x * size, y * size, Math.ceil(size), Math.ceil(size));
    }));
    // The map covers the square from -1 to 1; the circle has radius 0.6.
    context.strokeStyle = "#d33";
    context.lineWidth = 2;
    context.beginPath();
    context.arc(canvas.width / 2, canvas.height / 2, 0.6 * (canvas.width - size) / 2, 0, 2 * Math.PI);
    context.stroke();
}

// Shows an error on the page instead of only in the console.
export function showErrors() {
    const report = (error) => log(`Error: ${error?.message ?? error}`);
    window.addEventListener("error", (event) => report(event.error ?? event.message));
    window.addEventListener("unhandledrejection", (event) => report(event.reason));
}
