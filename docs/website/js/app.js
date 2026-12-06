// The site's entry: the appearance, the router, and the service worker (sw.js), which keeps the
// site for offline use and makes it installable as an app.

import { notify } from "./notify.js";
import { startRouter } from "./router.js";
import { startTheme } from "./theme.js";

startTheme();
startRouter();

// Chromium offers to install the site as an app: the header's button shows the offer.
const install = document.getElementById("install");
let offer = null;
addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    offer = event;
    install.hidden = false;
});
install.addEventListener("click", async () => {
    install.hidden = true;
    await offer?.prompt();
    offer = null;
});
addEventListener("appinstalled", () => {
    install.hidden = true;
    offer = null;
});

// The service worker needs a secure context: HTTPS, or http://localhost. Where the browser
// refuses it (a certificate it does not trust, say), the site works as before, only not offline.
if ("serviceWorker" in navigator && isSecureContext) {
    const firstVisit = navigator.serviceWorker.controller === null;
    navigator.serviceWorker.register("sw.js").then((registration) => {
        const worker = registration.installing;
        if (firstVisit && worker) {
            worker.addEventListener("statechange", () => {
                if (worker.state === "activated") {
                    notify("Ready to work offline");
                }
            });
        }
    }).catch((error) => {
        console.info(`No offline use: ${error.message}`);
    });
}
