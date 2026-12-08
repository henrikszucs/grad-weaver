// The site's entry: the appearance, the router, and the service worker (sw.js), which keeps the
// site for offline use (and lets a browser offer to install it as an app, from its own menu).

import { notify } from "./notify.js";
import { startRouter } from "./router.js";
import { startTheme } from "./theme.js";

startTheme();
startRouter();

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
