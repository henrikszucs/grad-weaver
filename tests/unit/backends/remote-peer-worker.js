// A second GradWeaver instance for tests/unit/backends/remote.test.js: a worker thread that loads the library
// from src/ on its own, adds a resource of the backend it is given (workerData.backend, "js" by
// default), and offers it over its port to the thread that made it, as a machine with a GPU would
// offer its GPU. It defines none of the trainer's own ops. The channel is made first, so that it
// holds what the trainer sends while the resource is added.

import { parentPort, workerData } from "node:worker_threads";
import gw from "../../../src/index.js";

const channel = gw.backend.createChannel(parentPort);
await gw.backend.addResource({ "id": "worker-cpu", "backend": workerData?.backend ?? "js" });
gw.backend.offerResources(channel, { "resources": ["worker-cpu"] });
