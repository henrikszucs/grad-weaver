// The commands that get each dependency on a platform (platform.js), planned without running
// anything. A command is { text: what a person types, argv: what runs, how, note }, where `how` is
// "auto" (npm run dependency runs it: no administrator needed), "system" (it needs root or an
// installer: npm run dependency -- --system runs it, shown first) or "manual" (only printed: an
// installer from the web piped into a shell, or the Node that runs this tool).

// The packages of each package manager that get a dependency (winget: package ids, one each).
const PACKAGES = {
    "git": { "apt": ["git"], "dnf": ["git"], "pacman": ["git"], "zypper": ["git"], "apk": ["git"], "brew": ["git"], "winget": ["Git.Git"] },
    // Debian's and Ubuntu's python3 has no venv (ensurepip) without python3-venv.
    "python": { "apt": ["python3", "python3-venv"], "dnf": ["python3"], "pacman": ["python"], "zypper": ["python3"], "apk": ["python3"], "brew": ["python"], "winget": ["Python.Python.3.13"] },
    // Mesa's lavapipe, a Vulkan driver that runs on the CPU, and the Vulkan loader, which Dawn
    // (the webgpu package) opens: an adapter where there is no GPU driver for Vulkan, as in WSL.
    "vulkan": { "apt": ["mesa-vulkan-drivers"], "dnf": ["mesa-vulkan-drivers", "vulkan-loader"], "pacman": ["vulkan-swrast", "vulkan-icd-loader"], "zypper": ["libvulkan_lvp", "libvulkan1"], "apk": ["mesa-vulkan-swrast", "vulkan-loader"] },
    "bun": { "brew": ["oven-sh/bun/bun"], "winget": ["Oven-sh.Bun"] },
    "deno": { "brew": ["deno"], "winget": ["DenoLand.Deno"], "pacman": ["deno"] }
};

// Installers from the web, which a person runs (they need unzip on Linux).
const INSTALLERS = {
    "bun": "curl -fsSL https://bun.com/install | bash",
    "deno": "curl -fsSL https://deno.land/install.sh | sh",
    "homebrew": "/bin/bash -c \"$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\"",
    "nvm": "curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash"
};

const command = (argv, how, note = null, text = argv.join(" ")) => ({ text, argv, how, note });
const manual = (text, note = null) => ({ text, "argv": null, "how": "manual", note });
const sudo = (platform, argv) => (platform.root || ["brew", "winget"].includes(platform.packageManager) ? argv : ["sudo", ...argv]);

/** The commands that install `packages` with the platform's package manager (several for winget). */
export function installPackages(platform, packages) {
    switch (platform.packageManager) {
        case "apt": return [command(sudo(platform, ["apt-get", "install", "-y", ...packages]), "system")];
        case "dnf": return [command(sudo(platform, ["dnf", "install", "-y", ...packages]), "system")];
        case "pacman": return [command(sudo(platform, ["pacman", "-S", "--needed", "--noconfirm", ...packages]), "system")];
        case "zypper": return [command(sudo(platform, ["zypper", "--non-interactive", "install", ...packages]), "system")];
        case "apk": return [command(sudo(platform, ["apk", "add", ...packages]), "system")];
        case "brew": return [command(["brew", "install", ...packages], "system")];
        case "winget": return packages.map((id) => command(["winget", "install", "--exact", "--id", id, "--accept-package-agreements", "--accept-source-agreements"], "system", null, `winget install --exact --id ${id}`));
        default: return [];
    }
}

// The commands of a dependency that a package manager has, or what to do where none is found.
function fromManager(platform, key, what) {
    const packages = PACKAGES[key][platform.packageManager];
    if (packages) {
        return installPackages(platform, packages);
    }
    if (platform.os === "macos" && !platform.packageManager && PACKAGES[key].brew) {
        return [manual(INSTALLERS.homebrew, "Homebrew first"), command(["brew", "install", ...PACKAGES[key].brew], "system")];
    }
    if (platform.os === "windows" && !platform.packageManager && PACKAGES[key].winget) {
        return [manual(`winget install --exact --id ${PACKAGES[key].winget[0]}`, "winget comes with Windows' App Installer (Microsoft Store)")];
    }
    return [manual(`install ${what} with the distribution's package manager`)];
}

/** The Node this tool needs, 24 or newer, which it never installs itself: it runs on Node. */
export function planNode(platform) {
    if (platform.os === "windows") {
        return [manual("winget install --exact --id OpenJS.NodeJS.LTS", "then a new terminal")];
    }
    if (platform.os === "macos") {
        return [manual("brew install node", platform.packageManager ? null : `after Homebrew: ${INSTALLERS.homebrew}`)];
    }
    // Linux distributions' own Node is mostly older than 24.
    return [manual(`${INSTALLERS.nvm}, then in a new terminal: nvm install 24`)];
}

/** npm, which comes with Node. */
export const planNpm = () => [manual("npm comes with Node: install Node again (see Node)")];

export const planGit = (platform) => fromManager(platform, "git", "git");

/** The npm packages of package.json. */
export const planPackages = () => [command(["npm", "install"], "auto")];

/**
 * Playwright's browsers: `download` the engines whose browser is not there, `libraries` those
 * whose browser is there but does not start (on Linux, system libraries it lacks).
 */
export function planBrowsers(platform, { download = [], libraries = [] }) {
    const steps = [];
    if (download.length > 0) {
        steps.push(command(["npx", "playwright", "install", ...download], "auto"));
    }
    const linux = ["linux", "wsl"].includes(platform.os);
    // Playwright installs the libraries its browsers need on Debian and Ubuntu only (apt).
    const needLibraries = linux ? [...new Set([...download, ...libraries])] : libraries;
    if (linux && needLibraries.length > 0) {
        if (platform.packageManager === "apt") {
            const argv = ["env", "PATH=$PATH", "npx", "playwright", "install-deps", ...needLibraries];
            const text = `${platform.root ? "" : "sudo "}env "PATH=$PATH" npx playwright install-deps ${needLibraries.join(" ")}`;
            steps.push(command(platform.root ? argv : ["sudo", ...argv], "system", "the browsers' system libraries", text));
        } else if (libraries.length > 0) {
            steps.push(manual(`install the libraries that the error names with ${platform.packageManager ?? "the package manager"}`, "Playwright installs them on Debian and Ubuntu only"));
        }
    } else if (libraries.length > 0) {
        steps.push(manual(`npx playwright install --force ${libraries.join(" ")}`, "the browser is there and does not start"));
    }
    return steps;
}

/** A newer NVIDIA driver, for the "cuda" backend: CUDA 13's, R580 or later. */
export function planCuda(platform) {
    return [manual(platform.os === "windows" ? "NVIDIA's driver of R580 or later (CUDA 13), from nvidia.com or Windows Update" : "NVIDIA's driver of R580 or later (CUDA 13), the distribution's or nvidia.com's")];
}

/**
 * A WebGPU adapter for the webgpu package (Dawn): Direct3D 12, Metal, or Vulkan on Linux; or with
 * `api` "vulkan", a device for the "vulkan" backend: a GPU driver with Vulkan, on Linux lavapipe too.
 */
export function planGpu(platform, api = "webgpu") {
    if (platform.os === "windows") {
        return [manual(api === "vulkan" ? "a GPU driver with Vulkan 1.3 (the GPU maker's)" : "a GPU driver with Direct3D 12 (Windows Update, or the GPU maker's)")];
    }
    if (platform.os === "macos") {
        return [manual(api === "vulkan" ? "the \"vulkan\" backend does not run on macOS yet" : "Metal comes with macOS: an Apple silicon or Metal-capable Mac")];
    }
    if (!["linux", "wsl"].includes(platform.os)) {
        return [manual(`no ${api === "vulkan" ? "Vulkan" : "WebGPU"} for Node on this platform`)];
    }
    const note = platform.os === "wsl" ? "WSL has no hardware Vulkan: Mesa's lavapipe, on the CPU" : "Mesa's lavapipe, on the CPU; a GPU's Vulkan driver serves too";
    return fromManager(platform, "vulkan", "Mesa's Vulkan drivers (lavapipe)").map((step) => ({ ...step, "note": step.note ?? note }));
}

/** Python 3.10 or newer, with venv, for .venvs/. */
export function planPython(platform) {
    const steps = fromManager(platform, "python", "Python 3.10 or newer, with venv");
    const notes = {
        "zypper": "on Leap, python3 is too old: python311 instead, and --python-path python3.11",
        "apk": "PyTorch and TensorFlow publish no builds for musl (Alpine)",
        "winget": "then a new terminal",
        "brew": "macOS's own python3 is 3.9, too old"
    };
    return steps.map((step) => ({ ...step, "note": step.note ?? notes[platform.packageManager] ?? null }));
}

/** Bun or Deno, for the platform examples. */
export function planRuntime(platform, key) {
    if (PACKAGES[key][platform.packageManager]) {
        return fromManager(platform, key, key);
    }
    if (["linux", "wsl", "macos"].includes(platform.os)) {
        return [manual(INSTALLERS[key], platform.os === "macos" ? null : "needs unzip")];
    }
    return fromManager(platform, key, key === "bun" ? "Bun" : "Deno");
}
