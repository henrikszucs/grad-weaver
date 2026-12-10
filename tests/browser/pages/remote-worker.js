// The second instance of tests/browser/pages/remote.js: a module worker that loads the built bundle, adds
// a "js" resource and offers it to the page that started it, over the worker's postMessage. The
// channel is made first, so that it holds what the page sends while the resource is added.

import gw from "/dist/gradweaver.mjs";

const channel = gw.backend.createChannel(self);
await gw.backend.addResource({ "id": "worker-cpu", "backend": "js" });
gw.backend.offerResources(channel, { "resources": ["worker-cpu"] });
