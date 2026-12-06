// Makes this machine's browsers trust the test server's certificate (npm run website -- --trust),
// or no longer (--untrust). On Windows, and from WSL for the Windows browsers, the certificate
// goes into the user's "Root" store with Windows' certutil, which asks first in a dialog of its
// own; Chrome and Edge read that store. Elsewhere it says what to run, since each system keeps
// its own store, and on Linux each browser its own.
//
// The certificate is the server's own, not a certificate authority's: it names only localhost
// and the addresses it lists, so its key can vouch for nothing else.

import { spawnSync } from "node:child_process";
import { X509Certificate } from "node:crypto";
import { readFileSync } from "node:fs";
import { CERTIFICATE_NAME } from "./certificate.js";

/** Whether this is Linux in WSL, whose browsers are Windows'. */
export function isWsl() {
    if (process.platform !== "linux") {
        return false;
    }
    if (process.env.WSL_DISTRO_NAME) {
        return true;
    }
    try {
        return /microsoft/i.test(readFileSync("/proc/version", "utf8"));
    } catch {
        return false;
    }
}

/** A certificate's SHA-1 thumbprint, as Windows and macOS name it: 40 hex digits. */
export function thumbprint(cert) {
    return new X509Certificate(cert).fingerprint.replace(/:/g, "").toLowerCase();
}

/**
 * How to trust the certificate `file` ("trust"), or stop trusting the one of `print` ("untrust"):
 * { command, args } to run, on Windows and in WSL (`windowsPath`: the file as Windows names it),
 * or { manual } elsewhere, the lines to show.
 */
export function trustCommand(action, { file = null, print = null, platform = process.platform, wsl = isWsl(), windowsPath = null }) {
    if (platform === "win32" || wsl) {
        const args = action === "trust" ? ["-user", "-addstore", "Root", windowsPath ?? file] : ["-user", "-delstore", "Root", print];
        return { "command": platform === "win32" ? "certutil" : "certutil.exe", args };
    }
    const keychain = "~/Library/Keychains/login.keychain-db";
    if (platform === "darwin") {
        return {
            "manual": action === "trust"
                ? [`security add-trusted-cert -r trustRoot -k ${keychain} "${file}"`]
                : [`security delete-certificate -Z ${print} ${keychain}`]
        };
    }
    return {
        "manual": action === "trust"
            ? [
                `certutil -d sql:$HOME/.pki/nssdb -A -t "P,," -n "${CERTIFICATE_NAME}" -i "${file}"   # Chrome and Chromium (certutil: libnss3-tools)`,
                "Firefox: Settings, Privacy & Security, View Certificates, Servers, Import."
            ]
            : [`certutil -d sql:$HOME/.pki/nssdb -D -n "${CERTIFICATE_NAME}"`]
    };
}

/** Whether changeTrust() changes the trust itself here (Windows, WSL), rather than saying how. */
export function canChangeTrust() {
    return process.platform === "win32" || isWsl();
}

/**
 * Trusts the certificate `file`, or stops trusting the one of `print`: "done"; "failed" (the
 * user declined, or certutil failed: it says why); or "shown", where the user is to run the
 * lines it logged.
 */
export function changeTrust(action, { file = null, print = null }, log) {
    const windowsPath = action === "trust" && process.platform !== "win32" && isWsl()
        ? spawnSync("wslpath", ["-w", file], { "encoding": "utf8" }).stdout?.trim() || null
        : null;
    const plan = trustCommand(action, { file, print, windowsPath });
    if (plan.manual) {
        log("Run this, then restart the browser:");
        for (const line of plan.manual) {
            log(`  ${line}`);
        }
        return "shown";
    }
    // certutil prints what it did; Windows asks in a dialog of its own before it changes the
    // root store, and certutil waits for the answer.
    const result = spawnSync(plan.command, plan.args, { "stdio": "inherit" });
    if (result.error) {
        log(`${plan.command} could not run: ${result.error.message}`);
        return "failed";
    }
    return result.status === 0 ? "done" : "failed";
}
