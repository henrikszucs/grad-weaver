// A short message at the bottom of the page: beercss's snackbar, which ui() shows for a while.

const snackbar = document.getElementById("snackbar");

export function notify(text, milliseconds = 3000) {
    snackbar.textContent = text;
    globalThis.ui?.("#snackbar", milliseconds);
}
