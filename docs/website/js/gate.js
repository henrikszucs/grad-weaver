// An item of a shelf that asks before it loads (`ask`, a demo): its page shows the item's place
// blurred, with a button that loads it and what that downloads (`download`). Nothing is fetched
// until the reader presses it; the rest of the page can be read and left meanwhile. Leaving the
// page answers no.

const escape = (text) => String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

// The blurred place: a sketch of a demo (a panel, a picture, bars of chances), behind the button.
const PREVIEW = `<div class="gate-preview" aria-hidden="true">
    <div class="gate-panel"><div class="gate-picture"></div><div class="gate-lines"><span></span><span></span><span></span></div></div>
    <div class="gate-panel"><div class="gate-bars">${[80, 35, 60, 20, 45].map((width) => `<span style="inline-size: ${width}%"></span>`).join("")}</div></div>
</div>`;

/**
 * Asks whether to load `item` into the page's .tool-body: resolves to true once the reader
 * chooses to, or to false when the page is left first.
 */
export function askToLoad(page, item) {
    const body = page.querySelector(".tool-body");
    body.innerHTML = `<div class="gate">${PREVIEW}
        <div class="gate-front">
            <button data-load><i>play_arrow</i><span>Load the demo</span></button>
            <p class="small-text">It downloads ${escape(item.download)}, and runs ${item.cpu ? "on your CPU, which is quickest for a network this small" : "on your GPU where the browser offers one, on your CPU otherwise"}. Nothing is sent anywhere, and the memory it
            uses is freed when you leave this page.</p>
        </div>
    </div>`;
    return new Promise((resolve) => {
        const finish = (answer) => {
            removeEventListener("hashchange", leave);
            resolve(answer);
        };
        const leave = () => finish(false);
        addEventListener("hashchange", leave);
        body.querySelector("[data-load]").addEventListener("click", () => finish(true), { "once": true });
    });
}
