// Electron. The model trains in the window (the renderer process, see renderer.mjs). That is
// Chromium, so it has WebGPU and WebGL as a browser does, and training there leaves the main
// process free.
//
// Run it:  npm run build && npx electron examples/getting-started/06-platforms/electron/main.mjs
//          (npx downloads Electron the first time.)
//
// In your own app: npm install gradweaver, and npm install --save-dev electron.
//
// The main process is Node.js, so GradWeaver works there too, as in ../node/main.mjs: for a
// model that needs no GPU, or for the native GPU backends of Node once they exist.

import { app, BrowserWindow } from "electron";
import { join } from "node:path";

app.whenReady().then(() => {
    // Electron's defaults keep Node.js out of the page (context isolation, sandbox).
    // GradWeaver needs nothing from Node.js in the page, so they can stay.
    const window = new BrowserWindow({ "width": 560, "height": 820, "title": "GradWeaver in Electron" });
    window.loadFile(join(import.meta.dirname, "index.html"));
});

app.on("window-all-closed", () => app.quit());
