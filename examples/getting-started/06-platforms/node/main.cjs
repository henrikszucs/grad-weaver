// Node.js, with CommonJS (`require`). require("gradweaver") loads the CommonJS build of the
// library; everything else works as with `import`.
//
// Run it:  npm run build && node examples/getting-started/06-platforms/node/main.cjs

const gw = require("gradweaver");

async function main() {
    // The demo is an ES module, which CommonJS loads with import(). It gets `gw` as an
    // argument, so it uses this copy of the library. (If it imported GradWeaver itself, it
    // would get the ES module build: a second copy, which does not know this one's resources.)
    const { mapAsText, trainCircle } = await import("../shared/demo.mjs");

    const resource = await gw.backend.addResource({ "backend": "auto" });
    const backend = gw.backend.listResources().find((info) => info.id === resource)?.backend;
    console.log(`Training on "${backend}"`);

    const result = await trainCircle(gw, { resource });
    console.log(mapAsText(result.map));
    console.log(`accuracy ${(result.accuracy * 100).toFixed(1)}%, trained in ${result.seconds.toFixed(2)} s`);

    await gw.backend.removeResource(resource);
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
