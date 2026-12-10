// The platform, from facts about the machine (facts.js reads them): Windows, macOS, Linux with its
// distribution and package manager, or WSL (Linux on Windows, which has no hardware Vulkan and
// whose browsers need Linux's system libraries). Pure: facts in, a platform out, so that every
// platform can be tested on any one.

// The package managers of Linux, by the distribution IDs of /etc/os-release (ID, then ID_LIKE) that
// use them, and the command that tells one is there where os-release names none of them.
const MANAGERS = {
    "apt": { "command": "apt-get", "ids": ["debian", "ubuntu", "linuxmint", "pop", "raspbian", "kali", "elementary", "zorin", "neon"] },
    "dnf": { "command": "dnf", "ids": ["fedora", "rhel", "centos", "rocky", "almalinux", "amzn", "ol", "nobara"] },
    "pacman": { "command": "pacman", "ids": ["arch", "manjaro", "endeavouros", "cachyos", "garuda", "artix"] },
    "zypper": { "command": "zypper", "ids": ["opensuse", "opensuse-tumbleweed", "opensuse-leap", "suse", "sles"] },
    "apk": { "command": "apk", "ids": ["alpine", "postmarketos"] }
};

/** The fields of an os-release file ({ ID: "debian", ... }), quotes removed; {} for null. */
export function parseOsRelease(text) {
    const fields = {};
    for (const line of (text ?? "").split(/\r?\n/)) {
        const match = /^([A-Z0-9_]+)=(.*)$/.exec(line.trim());
        if (match) {
            fields[match[1]] = match[2].replace(/^(["'])(.*)\1$/, "$2").replace(/\\(.)/g, "$1");
        }
    }
    return fields;
}

/** Which WSL a Linux is (1 or 2), or null where it is not one. */
export function wslVersion({ release = "", env = {}, wslInterop = false }) {
    if (!/microsoft/i.test(release) && !env.WSL_DISTRO_NAME && !env.WSL_INTEROP && !wslInterop) {
        return null;
    }
    // WSL 1's kernel is Windows pretending ("4.4.0-19041-Microsoft"); WSL 2's is a real one
    // ("5.15.167.4-microsoft-standard-WSL2", or "-microsoft-standard" in older ones).
    return /-Microsoft$/.test(release) ? 1 : 2;
}

/** The package manager of a Linux distribution, by its os-release fields, else by the commands there. */
export function linuxManager(fields, commands = []) {
    const ids = [fields.ID, ...(fields.ID_LIKE ?? "").split(/\s+/)].filter(Boolean).map((id) => id.toLowerCase());
    for (const id of ids) {
        const found = Object.keys(MANAGERS).find((manager) => MANAGERS[manager].ids.includes(id) || (manager === "zypper" && id.startsWith("opensuse")));
        if (found) {
            return found;
        }
    }
    return Object.keys(MANAGERS).find((manager) => commands.includes(MANAGERS[manager].command)) ?? null;
}

/**
 * The platform from facts: { platform (process.platform), release (os.release()), arch, osRelease
 * (the text of /etc/os-release, or null), wslInterop (whether /proc/sys/fs/binfmt_misc/WSLInterop
 * is there), env ({ WSL_DISTRO_NAME, WSL_INTEROP }), commands (the names of the commands found on
 * PATH, of those facts.js looks for), uid (null on Windows) }. Gives { os: "windows", "macos",
 * "linux", "wsl" or "other", name (for people), distribution ({ id, name } or null), wsl (1, 2 or
 * null), packageManager ("winget", "brew", "apt", "dnf", "pacman", "zypper", "apk" or null: none
 * found), root (whether commands run without sudo), arch }.
 */
export function detectPlatform(facts) {
    const { platform, arch = "", commands = [] } = facts;
    const base = { "distribution": null, "wsl": null, "root": false, arch };
    if (platform === "win32") {
        return { ...base, "os": "windows", "name": "Windows", "packageManager": commands.includes("winget") ? "winget" : null };
    }
    if (platform === "darwin") {
        return { ...base, "os": "macos", "name": "macOS", "packageManager": commands.includes("brew") ? "brew" : null, "root": facts.uid === 0 };
    }
    if (platform !== "linux") {
        return { ...base, "os": "other", "name": platform, "packageManager": null, "root": facts.uid === 0 };
    }
    const fields = parseOsRelease(facts.osRelease);
    const distribution = fields.ID ? { "id": fields.ID, "name": fields.PRETTY_NAME ?? fields.NAME ?? fields.ID } : null;
    const wsl = wslVersion(facts);
    return {
        ...base,
        "os": wsl ? "wsl" : "linux",
        "name": wsl ? `WSL ${wsl}` : "Linux",
        distribution,
        wsl,
        "packageManager": linuxManager(fields, commands),
        "root": facts.uid === 0
    };
}

/** The platform in a line: "WSL 2: Debian GNU/Linux 13 (trixie), apt, x64". */
export function describePlatform(platform) {
    const none = { "windows": "no winget", "macos": "no Homebrew", "linux": "no package manager found", "wsl": "no package manager found" };
    const manager = platform.packageManager ?? none[platform.os] ?? null;
    const parts = [platform.distribution?.name, manager, platform.arch, platform.root ? "as root" : null].filter(Boolean);
    return `${platform.name}${parts.length > 0 ? `: ${parts.join(", ")}` : ""}`;
}

/** The commands facts.js looks for on PATH: the package managers and sudo. */
export const LOOKED_FOR = ["winget", "brew", "sudo", ...Object.values(MANAGERS).map((manager) => manager.command)];
