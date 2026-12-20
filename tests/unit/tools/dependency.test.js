// npm run dependency (src/dependency/), the parts that decide without running anything: the
// platform from made-up facts (process.platform, os-release, WSL's markers), the commands planned
// for each platform and package manager, the pip commands of the Python environments, and the
// command line with its old options and the new. Nothing is installed and nothing is downloaded.

import assert from "node:assert/strict";
import { test } from "node:test";
import { parseArgs, PARTS } from "../../../src/dependency/args.js";
import { describePlatform, detectPlatform, parseOsRelease } from "../../../src/dependency/platform.js";
import { installPackages, planBrowsers, planGit, planGpu, planNode, planPython, planRuntime } from "../../../src/dependency/plans.js";
import { pipSteps } from "../../../src/dependency/python/environments.js";
import { CATEGORIES } from "../../categories.js";

const osRelease = (fields) => Object.entries(fields).map(([key, value]) => `${key}="${value}"`).join("\n");
const linux = (fields, more = {}) => detectPlatform({ "platform": "linux", "release": "6.12.0-1-amd64", "arch": "x64", "osRelease": osRelease(fields), "uid": 1000, ...more });

// A platform of each kind, as detectPlatform() makes them from facts.
const PLATFORMS = {
    "windows": detectPlatform({ "platform": "win32", "arch": "x64", "commands": ["winget"] }),
    "macos": detectPlatform({ "platform": "darwin", "arch": "arm64", "commands": ["brew"], "uid": 501 }),
    "macos without Homebrew": detectPlatform({ "platform": "darwin", "arch": "arm64", "commands": [], "uid": 501 }),
    "debian": linux({ "ID": "debian", "PRETTY_NAME": "Debian GNU/Linux 13 (trixie)" }),
    "ubuntu on WSL": linux({ "ID": "ubuntu", "ID_LIKE": "debian", "PRETTY_NAME": "Ubuntu 24.04.3 LTS" }, { "release": "5.15.167.4-microsoft-standard-WSL2", "env": { "WSL_DISTRO_NAME": "Ubuntu" } }),
    "fedora": linux({ "ID": "fedora", "PRETTY_NAME": "Fedora Linux 44" }),
    "arch": linux({ "ID": "arch", "PRETTY_NAME": "Arch Linux" }),
    "opensuse": linux({ "ID": "opensuse-tumbleweed", "ID_LIKE": "opensuse suse", "PRETTY_NAME": "openSUSE Tumbleweed" }),
    "alpine": linux({ "ID": "alpine", "PRETTY_NAME": "Alpine Linux v3.22" }),
    "debian as root": linux({ "ID": "debian" }, { "uid": 0 })
};

test("os-release: fields with and without quotes, escapes, comments and blank lines", () => {
    const fields = parseOsRelease("# a comment\nNAME=\"Fedora Linux\"\nID=fedora\n\nID_LIKE='rhel centos'\nPRETTY_NAME=\"A \\\"quoted\\\" name\"\r\n");
    assert.deepEqual(fields, { "NAME": "Fedora Linux", "ID": "fedora", "ID_LIKE": "rhel centos", "PRETTY_NAME": "A \"quoted\" name" });
    assert.deepEqual(parseOsRelease(null), {});
});

test("the platform: Windows, macOS, and Linux with its distribution and package manager", () => {
    assert.equal(PLATFORMS.windows.os, "windows");
    assert.equal(PLATFORMS.windows.packageManager, "winget");
    assert.equal(detectPlatform({ "platform": "win32", "commands": [] }).packageManager, null);
    assert.equal(PLATFORMS.macos.os, "macos");
    assert.equal(PLATFORMS.macos.packageManager, "brew");
    assert.equal(PLATFORMS["macos without Homebrew"].packageManager, null);
    const expected = { "debian": "apt", "ubuntu on WSL": "apt", "fedora": "dnf", "arch": "pacman", "opensuse": "zypper", "alpine": "apk" };
    for (const [name, manager] of Object.entries(expected)) {
        assert.equal(PLATFORMS[name].packageManager, manager, name);
    }
    // By ID_LIKE where the ID is not known, by the commands there where neither is.
    assert.equal(linux({ "ID": "rocky", "ID_LIKE": "rhel centos fedora" }).packageManager, "dnf");
    assert.equal(linux({ "ID": "manjaro", "ID_LIKE": "arch" }).packageManager, "pacman");
    assert.equal(linux({ "ID": "opensuse-leap", "ID_LIKE": "suse opensuse" }).packageManager, "zypper");
    assert.equal(linux({ "ID": "somedistro" }, { "commands": ["sudo", "zypper"] }).packageManager, "zypper");
    assert.equal(linux({ "ID": "somedistro" }).packageManager, null);
    assert.equal(detectPlatform({ "platform": "linux", "osRelease": null }).distribution, null);
    assert.equal(detectPlatform({ "platform": "freebsd" }).os, "other");
    assert.equal(PLATFORMS.debian.os, "linux");
    assert.equal(PLATFORMS.debian.root, false);
    assert.equal(PLATFORMS["debian as root"].root, true);
    assert.equal(describePlatform(PLATFORMS.debian), "Linux: Debian GNU/Linux 13 (trixie), apt, x64");
    assert.equal(describePlatform(PLATFORMS["macos without Homebrew"]), "macOS: no Homebrew, arm64");
});

test("WSL, by its kernel, its variables or its interop marker; WSL 1 by its kernel's name", () => {
    const ubuntu = PLATFORMS["ubuntu on WSL"];
    assert.equal(ubuntu.os, "wsl");
    assert.equal(ubuntu.wsl, 2);
    assert.equal(describePlatform(ubuntu), "WSL 2: Ubuntu 24.04.3 LTS, apt, x64");
    assert.equal(linux({ "ID": "debian" }, { "release": "4.4.0-19041-Microsoft" }).wsl, 1);
    assert.equal(linux({ "ID": "debian" }, { "release": "4.19.128-microsoft-standard" }).wsl, 2);
    assert.equal(linux({ "ID": "debian" }, { "release": "6.6.0-custom", "wslInterop": true }).os, "wsl");
    assert.equal(linux({ "ID": "debian" }, { "release": "6.6.0-custom", "env": { "WSL_INTEROP": "/run/WSL/1_interop" } }).os, "wsl");
    assert.equal(linux({ "ID": "debian" }).wsl, null);
});

const texts = (steps) => steps.map((step) => step.text);

test("a WebGPU adapter: Mesa's lavapipe by each package manager; nothing to install on Windows and macOS", () => {
    assert.deepEqual(texts(planGpu(PLATFORMS.debian)), ["sudo apt-get install -y mesa-vulkan-drivers"]);
    assert.deepEqual(texts(planGpu(PLATFORMS.fedora)), ["sudo dnf install -y mesa-vulkan-drivers vulkan-loader"]);
    assert.deepEqual(texts(planGpu(PLATFORMS.arch)), ["sudo pacman -S --needed --noconfirm vulkan-swrast vulkan-icd-loader"]);
    assert.deepEqual(texts(planGpu(PLATFORMS.opensuse)), ["sudo zypper --non-interactive install libvulkan_lvp libvulkan1"]);
    assert.deepEqual(texts(planGpu(PLATFORMS.alpine)), ["sudo apk add mesa-vulkan-swrast vulkan-loader"]);
    assert.deepEqual(texts(planGpu(PLATFORMS["debian as root"])), ["apt-get install -y mesa-vulkan-drivers"]);
    assert.match(planGpu(PLATFORMS["ubuntu on WSL"])[0].note, /WSL has no hardware Vulkan/);
    assert.equal(planGpu(PLATFORMS.debian)[0].how, "system");
    for (const os of ["windows", "macos"]) {
        assert.deepEqual(planGpu(PLATFORMS[os]).map((step) => step.how), ["manual"], os);
    }
});

test("Playwright's browsers: downloaded without root; their libraries with apt only, by sudo with this PATH", () => {
    const all = ["chromium", "firefox", "webkit"];
    const debian = planBrowsers(PLATFORMS.debian, { "download": all });
    assert.deepEqual(texts(debian), ["npx playwright install chromium firefox webkit", "sudo env \"PATH=$PATH\" npx playwright install-deps chromium firefox webkit"]);
    assert.deepEqual(debian.map((step) => step.how), ["auto", "system"]);
    assert.deepEqual(debian[1].argv, ["sudo", "env", "PATH=$PATH", "npx", "playwright", "install-deps", "chromium", "firefox", "webkit"]);
    assert.deepEqual(texts(planBrowsers(PLATFORMS["ubuntu on WSL"], { "libraries": ["webkit"] })), ["sudo env \"PATH=$PATH\" npx playwright install-deps webkit"]);
    const fedora = planBrowsers(PLATFORMS.fedora, { "download": ["firefox"], "libraries": ["webkit"] });
    assert.deepEqual(fedora.map((step) => step.how), ["auto", "manual"]);
    assert.match(fedora[1].note, /Debian and Ubuntu only/);
    assert.deepEqual(texts(planBrowsers(PLATFORMS.windows, { "download": all })), ["npx playwright install chromium firefox webkit"]);
    assert.deepEqual(planBrowsers(PLATFORMS.macos, { "libraries": ["webkit"] }).map((step) => step.how), ["manual"]);
    assert.deepEqual(planBrowsers(PLATFORMS.debian, {}), []);
});

test("Python, git, Node, Bun and Deno: each platform's command, and whether a script may run it", () => {
    assert.deepEqual(texts(planPython(PLATFORMS.debian)), ["sudo apt-get install -y python3 python3-venv"]);
    assert.deepEqual(texts(planPython(PLATFORMS.fedora)), ["sudo dnf install -y python3"]);
    assert.deepEqual(texts(planPython(PLATFORMS.arch)), ["sudo pacman -S --needed --noconfirm python"]);
    assert.match(planPython(PLATFORMS.alpine)[0].note, /musl/);
    assert.match(planPython(PLATFORMS.opensuse)[0].note, /Leap/);
    assert.deepEqual(texts(planPython(PLATFORMS.windows)), ["winget install --exact --id Python.Python.3.13"]);
    assert.ok(planPython(PLATFORMS.windows)[0].argv.includes("--accept-source-agreements"));
    assert.deepEqual(texts(planPython(PLATFORMS.macos)), ["brew install python"]);
    // Without Homebrew, Homebrew's installer first, by hand.
    assert.deepEqual(planPython(PLATFORMS["macos without Homebrew"]).map((step) => step.how), ["manual", "system"]);
    assert.deepEqual(texts(planGit(PLATFORMS.opensuse)), ["sudo zypper --non-interactive install git"]);
    assert.deepEqual(texts(planGit(PLATFORMS.windows)), ["winget install --exact --id Git.Git"]);
    assert.match(planNode(PLATFORMS.debian)[0].text, /nvm install 24/);
    assert.match(planNode(PLATFORMS.windows)[0].text, /OpenJS\.NodeJS\.LTS/);
    for (const platform of Object.values(PLATFORMS)) {
        assert.deepEqual(planNode(platform).map((step) => step.how), ["manual"], "Node is never installed by the tool that runs on it");
    }
    assert.deepEqual(texts(planRuntime(PLATFORMS.debian, "bun")), ["curl -fsSL https://bun.com/install | bash"]);
    assert.equal(planRuntime(PLATFORMS.debian, "bun")[0].how, "manual");
    assert.deepEqual(texts(planRuntime(PLATFORMS.arch, "deno")), ["sudo pacman -S --needed --noconfirm deno"]);
    assert.deepEqual(texts(planRuntime(PLATFORMS.windows, "bun")), ["winget install --exact --id Oven-sh.Bun"]);
    assert.deepEqual(texts(planRuntime(PLATFORMS.macos, "deno")), ["brew install deno"]);
    assert.deepEqual(texts(planRuntime(PLATFORMS["macos without Homebrew"], "deno")), ["curl -fsSL https://deno.land/install.sh | sh"]);
    assert.deepEqual(installPackages({ "packageManager": "winget" }, ["A.B", "C.D"]).map((step) => step.argv.at(4)), ["A.B", "C.D"]);
});

test("every planned command has a form a script can run where it may run, and sudo only where not root", () => {
    for (const [name, platform] of Object.entries(PLATFORMS)) {
        const steps = [planGpu, planPython, planGit, planNode, (each) => planBrowsers(each, { "download": ["webkit"], "libraries": ["firefox"] }), (each) => planRuntime(each, "bun"), (each) => planRuntime(each, "deno")].flatMap((plan) => plan(platform));
        for (const step of steps) {
            assert.ok(["auto", "system", "manual"].includes(step.how), `${name}: ${step.text}`);
            assert.equal(step.argv === null, step.how === "manual", `${name}: ${step.text}`);
            assert.equal(step.argv?.[0] === "sudo", step.how === "system" && ["linux", "wsl"].includes(platform.os) && !platform.root, `${name}: ${step.text}`);
        }
    }
});

test("the pip commands of the environments: PyTorch's own index, CUDA builds where there is a GPU", () => {
    assert.deepEqual(pipSteps("pytorch", null, null, "linux"), [["install", "--index-url", "https://download.pytorch.org/whl/cpu", "torch", "torchvision"], ["install", "safetensors", "numpy", "transformers==5.27.1"]]);
    const cpuBuild = { "found": { "torch": "torch 2.9.0+cpu", "torchvision": "torchvision 0.24.0+cpu", "safetensors": "x", "numpy": "y", "transformers": "z" }, "cuda": false };
    assert.deepEqual(pipSteps("pytorch", cpuBuild, null, "linux"), []);
    assert.deepEqual(pipSteps("pytorch", cpuBuild, "RTX", "win32"), [["uninstall", "--yes", "torch", "torchvision"], ["install", "--index-url", "https://download.pytorch.org/whl/cu130", "torch", "torchvision"]]);
    assert.deepEqual(pipSteps("pytorch", null, null, "darwin")[0], ["install", "torch", "torchvision"]);
    // torchvision added beside the torch there, which is named so that pip keeps it.
    const withoutVision = { "found": { "torch": "torch 2.9.0+cpu", "safetensors": "x", "numpy": "y", "transformers": "z" }, "cuda": false };
    assert.deepEqual(pipSteps("pytorch", withoutVision, null, "linux"), [["install", "--index-url", "https://download.pytorch.org/whl/cpu", "torchvision", "torch==2.9.0+cpu"]]);
    assert.deepEqual(pipSteps("tensorflow", null, "RTX", "linux"), [["install", "tensorflow[and-cuda]"]]);
    assert.deepEqual(pipSteps("tensorflow", null, "RTX", "win32"), [["install", "tensorflow"]]);
    assert.deepEqual(pipSteps("tensorflow", { "found": { "tensorflow": "a", "keras": "b" }, "cuda": false }, null, "linux"), []);
});

const KNOWN = { "datasets": ["mnist", "iris", "cifar10"], "frameworks": ["pytorch", "tensorflow"], "categories": CATEGORIES };
const parse = (...args) => parseArgs(args, KNOWN);
const EVERY = Object.keys(PARTS);

test("the command line: the old options keep their meaning", () => {
    assert.deepEqual(parse().parts, EVERY);
    assert.equal(parse().named, false);
    assert.deepEqual(parse("--datasets").parts, ["datasets"]);
    assert.deepEqual(parse("--python").parts, ["python"]);
    assert.deepEqual(parse("--datasets", "--python").parts, ["python", "datasets"]);
    const names = parse("mnist", "iris");
    assert.deepEqual([names.parts, names.datasets], [["datasets"], ["mnist", "iris"]]);
    const framework = parse("pytorch", "--cpu", "--python-path", "python3.12");
    assert.deepEqual([framework.parts, framework.frameworks, framework.cpu, framework.pythonPath], [["python"], ["pytorch"], true, "python3.12"]);
    const check = parse("--check");
    assert.deepEqual([check.check, check.parts], [true, EVERY]);
    assert.equal(parse("--datasets", "--check").check, true);
    assert.match(parse("--python-path").error, /--python-path needs/);
    assert.match(parse("--python-path", "--check").error, /--python-path needs/);
    assert.match(parse("mnistt").error, /Unknown argument mnistt.*the datasets: mnist, iris, cifar10/);
});

test("the command line: the new parts, --for a category, --strict and --system", () => {
    assert.deepEqual(parse("--packages", "--gpu").parts, ["packages", "gpu"]);
    assert.deepEqual(parse("--tools", "--browsers", "--runtimes").parts, ["tools", "browsers", "runtimes"]);
    const browser = parse("--for", "browser");
    assert.deepEqual([browser.parts, browser.for, browser.named], [["tools", "packages", "browsers"], ["browser"], true]);
    assert.deepEqual(parse("--for", "unit").parts, ["tools", "packages"]);
    assert.deepEqual(parse("--for", "gpu").parts, ["tools", "packages", "gpu"]);
    const reference = parse("--for", "reference");
    assert.deepEqual([reference.parts, reference.frameworks], [["tools", "packages", "python"], ["pytorch", "tensorflow"]]);
    assert.deepEqual(parse("--for", "reference", "pytorch").frameworks, ["pytorch"]);
    assert.deepEqual(parse("--for", "datasets", "--for", "package").parts, ["tools", "packages", "datasets"]);
    assert.match(parse("--for", "nothing").error, /no test category "nothing".*unit, conformance/);
    assert.match(parse("--for").error, /--for needs a test category/);
    const flags = parse("--check", "--strict", "--system");
    assert.deepEqual([flags.check, flags.strict, flags.system], [true, true, true]);
    assert.equal(parse("--help").help, true);
});
