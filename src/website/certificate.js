// A self-signed TLS certificate for the website's test server (src/serve.js), made with
// node:crypto alone, so that the server needs neither OpenSSL nor a package: an ECDSA P-256 key,
// and an X.509 v3 certificate for the given host names and IP addresses, signed with that key.
// The DER is written here by hand: node:crypto signs and parses certificates, but does not make
// them.

import { createHash, generateKeyPairSync, randomBytes, sign, X509Certificate } from "node:crypto";
import { isIP } from "node:net";
import { domainToASCII } from "node:url";

// DER: a tag, the length of the contents (short form below 128, else the bytes of the length
// after 0x80 + their count), and the contents.
function der(tag, ...contents) {
    const body = Buffer.concat(contents);
    let length;
    if (body.length < 0x80) {
        length = Buffer.from([body.length]);
    } else {
        const bytes = [];
        for (let rest = body.length; rest > 0; rest = Math.floor(rest / 256)) {
            bytes.unshift(rest % 256);
        }
        length = Buffer.from([0x80 + bytes.length, ...bytes]);
    }
    return Buffer.concat([Buffer.from([tag]), length, body]);
}

const sequence = (...items) => der(0x30, ...items);
const set = (...items) => der(0x31, ...items);
const octets = (bytes) => der(0x04, bytes);
const utf8 = (text) => der(0x0c, Buffer.from(text, "utf8"));
const explicit = (number, item) => der(0xa0 + number, item);

// An object identifier: the first two arcs in one byte, then each arc in base 128, every byte
// but its last with the high bit set.
function oid(text) {
    const [first, second, ...rest] = text.split(".").map(Number);
    const bytes = [first * 40 + second];
    for (const arc of rest) {
        const digits = [];
        for (let value = arc; ; value = Math.floor(value / 128)) {
            digits.unshift(value % 128);
            if (value < 128) {
                break;
            }
        }
        bytes.push(...digits.map((digit, index) => (index < digits.length - 1 ? digit | 0x80 : digit)));
    }
    return der(0x06, Buffer.from(bytes));
}

// A positive INTEGER from bytes: a leading 0 where the high bit is set.
const integer = (bytes) => der(0x02, bytes[0] & 0x80 ? Buffer.concat([Buffer.from([0]), bytes]) : bytes);

// UTCTime (YYMMDDHHMMSSZ) up to 2049, GeneralizedTime (YYYYMMDDHHMMSSZ) from 2050 on (RFC 5280).
function time(date) {
    const text = date.toISOString().replace(/[-:T]/g, "").slice(0, 14) + "Z";
    return date.getUTCFullYear() < 2050 ? der(0x17, Buffer.from(text.slice(2))) : der(0x18, Buffer.from(text));
}

// One subjectAltName entry: dNSName [2] or iPAddress [7], both implicit and primitive.
function alternativeName(host) {
    const version = isIP(host);
    if (version === 4) {
        return der(0x87, Buffer.from(host.split(".").map(Number)));
    }
    if (version === 6) {
        return der(0x87, ipv6Bytes(host));
    }
    return der(0x82, Buffer.from(asciiHost(host), "ascii"));
}

// A host name as a certificate holds it: in ASCII, a name of other letters as its A-label
// ("büro-pc": "xn--bro-pc-3ya").
const asciiHost = (host) => domainToASCII(host) || host;

/** Whether a certificate (PEM) names every one of `hosts`, names and IP addresses. */
export function namesEvery(cert, hosts) {
    const x509 = new X509Certificate(cert);
    return hosts.every((host) => (isIP(host) === 0 ? x509.checkHost(asciiHost(host)) : x509.checkIP(host)) !== undefined);
}

// The 16 bytes of an IPv6 address, "::" expanded to the zeros it stands for, and an IPv4
// address at its end ("::ffff:127.0.0.1") as the two groups it is.
function ipv6Bytes(address) {
    const host = address.replace(/(\d+)\.(\d+)\.(\d+)\.(\d+)$/, (_, a, b, c, d) => `${(a * 256 + Number(b)).toString(16)}:${(c * 256 + Number(d)).toString(16)}`);
    const [head, tail = ""] = host.split("::");
    const groups = (part) => (part === "" ? [] : part.split(":").map((group) => parseInt(group, 16)));
    const left = groups(head);
    const right = host.includes("::") ? groups(tail) : [];
    const all = [...left, ...new Array(8 - left.length - right.length).fill(0), ...right];
    return Buffer.from(all.flatMap((group) => [group >> 8, group & 0xff]));
}

function extension(id, critical, value) {
    return sequence(oid(id), ...(critical ? [der(0x01, Buffer.from([0xff]))] : []), octets(value));
}

const pem = (label, bytes) => `-----BEGIN ${label}-----\n${bytes.toString("base64").match(/.{1,64}/g).join("\n")}\n-----END ${label}-----\n`;

/** The certificate's subject: what a system's certificate store, and its prompts, show. */
export const CERTIFICATE_NAME = "GradWeaver test server";

/**
 * A new key and a self-signed certificate for `hosts` (names and IP addresses), valid from a day
 * before now (clocks differ) for `days` days: { key, cert }, both PEM text, as `https` takes them.
 * Browsers check only the hosts; the common name is `name`, for people. 365 days by default:
 * browsers refuse a server certificate that is valid for much longer.
 */
export function selfSignedCertificate({ hosts = ["localhost", "127.0.0.1", "::1"], days = 365, now = new Date(), name: common = CERTIFICATE_NAME } = {}) {
    const { privateKey, publicKey } = generateKeyPairSync("ec", { "namedCurve": "prime256v1" });
    const spki = publicKey.export({ "type": "spki", "format": "der" });
    const ecdsaWithSha256 = sequence(oid("1.2.840.10045.4.3.2"));
    const name = sequence(set(sequence(oid("2.5.4.3"), utf8(common))));
    // Positive, and of 16 bytes in DER: a first byte from 0x40 to 0x7f needs no leading zero and
    // is no zero that DER would drop (strict parsers refuse an integer that is not minimal).
    const serial = randomBytes(16);
    serial[0] = (serial[0] & 0x3f) | 0x40;
    const notBefore = new Date(now.getTime() - 24 * 3600 * 1000);
    const notAfter = new Date(now.getTime() + days * 24 * 3600 * 1000);
    // The key identifier: SHA-1 of the public key's bits (RFC 5280, 4.2.1.2, method 1). The key
    // is uncompressed, 65 bytes, at the end of the SubjectPublicKeyInfo.
    const keyId = createHash("sha1").update(spki.subarray(spki.length - 65)).digest();
    const extensions = sequence(
        // basicConstraints, critical: not a certificate authority (an empty sequence: cA false).
        extension("2.5.29.19", true, sequence()),
        // keyUsage, critical: digitalSignature, which ECDSA key exchange uses.
        extension("2.5.29.15", true, der(0x03, Buffer.from([0x07, 0x80]))),
        // extKeyUsage: a TLS server (macOS requires it).
        extension("2.5.29.37", false, sequence(oid("1.3.6.1.5.5.7.3.1"))),
        // subjectAltName: what browsers check the address against.
        extension("2.5.29.17", false, sequence(...hosts.map(alternativeName))),
        // subjectKeyIdentifier.
        extension("2.5.29.14", false, octets(keyId))
    );
    const tbs = sequence(
        explicit(0, integer(Buffer.from([2]))),
        integer(serial),
        ecdsaWithSha256,
        name,
        sequence(time(notBefore), time(notAfter)),
        name,
        spki,
        explicit(3, extensions)
    );
    // An ECDSA signature from node:crypto is DER already (r and s in a SEQUENCE).
    const signature = sign("sha256", tbs, privateKey);
    const certificate = sequence(tbs, ecdsaWithSha256, der(0x03, Buffer.from([0]), signature));
    return {
        "key": privateKey.export({ "type": "pkcs8", "format": "pem" }),
        "cert": pem("CERTIFICATE", certificate)
    };
}
