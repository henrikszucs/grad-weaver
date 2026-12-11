// A short message at the bottom of the page: beercss's snackbar, which ui() shows for a while.
// ui() takes the focus from the page a moment later: the element that had it gets it back, so
// that a message (such as "Ready to work offline", which comes when it comes) never interrupts
// typing. A click elsewhere in that moment keeps its own focus.

const snackbar = document.getElementById("snackbar");
const MOMENT = 500;

export function notify(text, milliseconds = 3000) {
    snackbar.textContent = text;
    const focused = document.activeElement;
    globalThis.ui?.("#snackbar", milliseconds);
    if (focused === null || focused === document.body) {
        return;
    }
    const back = () => setTimeout(() => {
        if (document.activeElement === null || document.activeElement === document.body) {
            focused.focus({ "preventScroll": true });
        }
    });
    focused.addEventListener("blur", back, { "once": true });
    setTimeout(() => focused.removeEventListener("blur", back), MOMENT);
}
