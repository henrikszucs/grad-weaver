// The site's appearance: the light, dark or system mode, and a colour from which Material's
// dynamic colour makes the whole palette (vendor/material-dynamic-colors, loaded only when a
// colour is chosen). Kept in localStorage with the palette made, which the script at the top of
// index.html's body applies before the page is drawn.
//
// beercss's ui("mode") and ui("theme") are not used: "auto" there is decided once, not when the
// system's mode changes, and the palette it keeps cannot go back to beercss's own.

const KEY = "gradweaver-site-appearance";

// The colours offered. Green is the default, whose palette css/palette.css holds (made from GREEN
// as the others are made here); the others are made when chosen.
const GREEN = "#2e7d32";
const COLORS = [
    { "name": "Green", "value": null, "swatch": GREEN },
    { "name": "Blue", "value": "#1565c0" },
    { "name": "Teal", "value": "#00796b" },
    { "name": "Amber", "value": "#c77700" },
    { "name": "Red", "value": "#c62828" },
    { "name": "Pink", "value": "#ad1457" },
    { "name": "Purple", "value": "#6750a4" }
];

const media = matchMedia("(prefers-color-scheme: dark)");
let state = read();
// The colour asked for last: a palette made for an older choice is dropped.
let wanted = state.color;

function read() {
    try {
        const saved = JSON.parse(localStorage.getItem(KEY));
        if (saved && ["light", "dark", "auto"].includes(saved.mode)) {
            // Green chosen when it was not the default is the default now.
            const color = saved.color === GREEN ? null : saved.color ?? null;
            return { "mode": saved.mode, color, "palette": color === null ? null : saved.palette ?? null };
        }
    } catch {
        // Nothing kept, or storage is blocked: the defaults.
    }
    return { "mode": "auto", "color": null, "palette": null };
}

function write() {
    try {
        localStorage.setItem(KEY, JSON.stringify(state));
    } catch {
        // Storage is blocked (some private windows): the choice lasts for this visit.
    }
}

// The palette of a colour, as the CSS variables of each mode: "--primary:#...;--on-primary:...".
async function paletteOf(color) {
    const { "default": materialDynamicColors } = await import("../vendor/material-dynamic-colors/material-dynamic-colors.min.js");
    const scheme = await materialDynamicColors(color);
    const css = (roles) => Object.entries(roles)
        .map(([role, value]) => `--${role.replace(/([a-z0-9])([A-Z])/g, "$1-$2").toLowerCase()}:${value};`)
        .join("");
    return { "light": css(scheme.light), "dark": css(scheme.dark) };
}

function apply() {
    const dark = state.mode === "dark" || (state.mode === "auto" && media.matches);
    const body = document.body;
    body.classList.toggle("dark", dark);
    body.classList.toggle("light", !dark);
    if (state.palette) {
        body.setAttribute("style", state.palette[dark ? "dark" : "light"]);
    } else {
        body.removeAttribute("style");
    }
    // The browser's own bars (a phone's, an installed app's title bar) take the header's colour,
    // the page's surface.
    const surface = getComputedStyle(body).getPropertyValue("--surface").trim();
    document.querySelector("meta[name=\"theme-color\"]")?.setAttribute("content", surface);
    showChoice();
}

function showChoice() {
    for (const button of document.querySelectorAll("#mode-buttons [data-mode]")) {
        button.classList.toggle("active", button.dataset.mode === state.mode);
        button.setAttribute("aria-pressed", String(button.dataset.mode === state.mode));
    }
    const preset = COLORS.some((color) => color.value === state.color);
    for (const swatch of document.querySelectorAll("#colors .swatch")) {
        const active = swatch.classList.contains("custom") ? !preset : swatch.dataset.color === String(state.color);
        swatch.classList.toggle("active", active);
        swatch.setAttribute("aria-pressed", String(active));
    }
}

export function setMode(mode) {
    state = { ...state, mode };
    write();
    apply();
}

export async function setColor(color) {
    wanted = color;
    const palette = color === null ? null : await paletteOf(color);
    if (wanted !== color) {
        return;
    }
    state = { ...state, color, palette };
    write();
    apply();
}

function swatches() {
    const presets = COLORS.map((color) => `
        <button class="circle swatch" style="--swatch:${color.swatch ?? color.value}" data-color="${color.value}"
            aria-label="${color.name}" title="${color.name}"><i>check</i></button>`);
    const custom = `
        <label class="button circle swatch custom" title="A colour of your own">
            <i>colorize</i>
            <input type="color" value="${GREEN}" aria-label="A colour of your own">
        </label>`;
    return presets.join("") + custom;
}

export function startTheme() {
    const colors = document.getElementById("colors");
    colors.innerHTML = swatches();
    colors.addEventListener("click", (event) => {
        const button = event.target.closest("button[data-color]");
        if (button) {
            setColor(button.dataset.color === "null" ? null : button.dataset.color);
        }
    });
    // "change", not "input": a palette is made once the colour is chosen, not for every step of
    // a drag across the picker.
    colors.querySelector("input[type=color]").addEventListener("change", (event) => setColor(event.target.value));
    document.getElementById("mode-buttons").addEventListener("click", (event) => {
        const button = event.target.closest("[data-mode]");
        if (button) {
            setMode(button.dataset.mode);
        }
    });
    media.addEventListener("change", () => {
        if (state.mode === "auto") {
            apply();
        }
    });
    apply();
}
