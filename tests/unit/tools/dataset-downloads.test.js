// The datasets' downloads without a network (datasets/issuers.mjs): which failures are of a
// certificate chain that lacks an issuer, where a certificate names its issuer, and which issuer
// fetched from there is kept: only one that one of Node's roots signed.

import assert from "node:assert/strict";
import { X509Certificate } from "node:crypto";
import { test } from "node:test";
import tls from "node:tls";
import { issuerAddresses, missesIssuer, vouchedIssuer } from "../../../datasets/issuers.mjs";

test("missesIssuer tells a chain without its issuer from other failures of a fetch", () => {
    const failed = (code) => Object.assign(new TypeError("fetch failed"), { "cause": Object.assign(new Error("tls"), { code }) });
    assert.equal(missesIssuer(failed("UNABLE_TO_VERIFY_LEAF_SIGNATURE")), true);
    assert.equal(missesIssuer(failed("UNABLE_TO_GET_ISSUER_CERT_LOCALLY")), true);
    assert.equal(missesIssuer(Object.assign(new Error("tls"), { "code": "UNABLE_TO_GET_ISSUER_CERT" })), true);
    for (const code of ["CERT_HAS_EXPIRED", "DEPTH_ZERO_SELF_SIGNED_CERT", "ECONNRESET", "ENOTFOUND"]) {
        assert.equal(missesIssuer(failed(code)), false, code);
    }
    assert.equal(missesIssuer(new Error("the server answered 404")), false);
    assert.equal(missesIssuer(undefined), false);
});

test("issuerAddresses reads the issuer's addresses of a certificate's infoAccess, not its OCSP's", () => {
    const infoAccess = "OCSP - URI:http://ocsps.ssl.com\nCA Issuers - URI:http://cert.ssl.com/SSL.com-TLS-I-RSA-R1.cer\n";
    assert.deepEqual(issuerAddresses(infoAccess), ["http://cert.ssl.com/SSL.com-TLS-I-RSA-R1.cer"]);
    assert.deepEqual(issuerAddresses("CA Issuers - URI:http://a.example/1.cer\nCA Issuers - URI:http://b.example/2.p7c"), ["http://a.example/1.cer", "http://b.example/2.p7c"]);
    assert.deepEqual(issuerAddresses("OCSP - URI:http://ocsp.example"), []);
    assert.deepEqual(issuerAddresses(undefined), []);
});

test("vouchedIssuer keeps an issuer that signed the certificate only where one of the roots signed it", () => {
    // Node's own roots, each self-signed: a root vouches for itself, and two roots of different
    // names for neither.
    const roots = tls.rootCertificates.map((pem) => new X509Certificate(pem));
    const [first, second] = [roots[0], roots.find((root) => root.subject !== roots[0].subject && root.issuer !== roots[0].subject)];
    assert.equal(vouchedIssuer(first, first, [second, first]), true, "an issuer that a root signed");
    // An attacker's CA, which signs its own certificate and the server's: no root signed it.
    assert.equal(vouchedIssuer(first, first, [second]), false, "an issuer that only signs itself");
    assert.equal(vouchedIssuer(first, second, [second]), false, "an issuer that did not sign the certificate");
});
