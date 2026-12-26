// A server whose certificate chain leaves out the issuer of its certificate fails Node's check of
// it (Cora's server, since its certificate was renewed: it sends the issuer of the one before),
// where a browser fetches the missing issuer from the address the certificate names (its Authority
// Information Access) and goes on. completeChain() does that for a download: it reads the server's
// certificate without checking it, fetches the issuer it names, and keeps that only where it signs
// the certificate and is itself signed by one of the roots Node trusts, a CA that the server could
// have sent in its chain; it then adds it to the certificates Node trusts, and the download's own
// connection is checked as any other. Every file is checked against its SHA-256 besides (files.mjs).

import { X509Certificate } from "node:crypto";
import tls from "node:tls";

// The codes of Node's check of a chain that does not reach a certificate it trusts.
const MISSING = new Set(["UNABLE_TO_VERIFY_LEAF_SIGNATURE", "UNABLE_TO_GET_ISSUER_CERT_LOCALLY", "UNABLE_TO_GET_ISSUER_CERT"]);

/** Whether a fetch failed because the server's chain lacks an issuer. */
export const missesIssuer = (error) => MISSING.has(error?.cause?.code ?? error?.code);

/** The addresses of the issuer's certificate in a certificate's infoAccess text. */
export function issuerAddresses(infoAccess) {
    const prefix = "CA Issuers - URI:";
    return (infoAccess ?? "").split("\n").filter((line) => line.startsWith(prefix)).map((line) => line.slice(prefix.length).trim());
}

/**
 * Whether `issuer` (X509Certificate) is a CA that issued and signed `certificate` and that one of
 * `roots` issued and signed: one that the server could have sent in its chain. A certificate the
 * server names but no root vouches for, such as one that only signs itself, is not.
 */
export function vouchedIssuer(certificate, issuer, roots) {
    const signs = (signer, signed) => signed.checkIssued(signer) && signed.verify(signer.publicKey);
    return issuer.ca && signs(issuer, certificate) && roots.some((root) => signs(root, issuer));
}

// The certificate the server of `url` presents, unchecked: only its issuer's address is read from it.
function serverCertificate(url) {
    return new Promise((resolve, reject) => {
        const socket = tls.connect({ "host": url.hostname, "port": Number(url.port || 443), "servername": url.hostname, "rejectUnauthorized": false }, () => {
            const certificate = socket.getPeerX509Certificate();
            socket.end();
            resolve(certificate);
        });
        socket.on("error", reject);
    });
}

/**
 * Adds to the certificates Node trusts the issuer that the server of `address` leaves out of its
 * chain, from its certificate's issuer address. Resolves to whether it added one: false where Node
 * cannot add certificates (before 24.5), or where no issuer address gives one that a root vouches
 * for (vouchedIssuer()).
 */
export async function completeChain(address) {
    if (typeof tls.setDefaultCACertificates !== "function") {
        return false;
    }
    const certificate = await serverCertificate(new URL(address));
    const trusted = tls.getCACertificates("default");
    const roots = trusted.map((pem) => new X509Certificate(pem));
    for (const location of issuerAddresses(certificate?.infoAccess)) {
        try {
            const issuer = new X509Certificate(new Uint8Array(await (await fetch(location)).arrayBuffer()));
            if (vouchedIssuer(certificate, issuer, roots)) {
                tls.setDefaultCACertificates([...trusted, issuer.toString()]);
                return true;
            }
        } catch {
            // Not a certificate, or not reachable: the next address, if any.
        }
    }
    return false;
}
