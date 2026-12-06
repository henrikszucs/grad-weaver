// The website's test server, as src/serve.js (npm run website) and the tests use it: the static
// server for docs/website/, and the self-signed certificate it serves HTTPS with.

export { selfSignedCertificate } from "./certificate.js";
export { createWebsiteServer, fileOf, websiteHandler } from "./server.js";
