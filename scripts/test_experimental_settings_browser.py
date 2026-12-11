#!/usr/bin/env python3
"""Firefox regression for the production Settings/rail scripts and shared live DOM nodes."""
import argparse
import json
import test_experimental_sidebar_browser as harness

harness.SCRIPTS = (
    "experimental-settings", "navigation-sidebar", "workflow-mode",
    "local-plugin-preferences",
)

TEST = r"""
(async () => {
    const $ = id => document.getElementById(id), checks = [];
    const assert = (test, message) => {if (!test) throw Error(message); checks.push(message);};
    async function until(fn, message) {
        for (let i = 0; i < 140; i++) {
            if (fn()) return;
            await new Promise(resolve => setTimeout(resolve, 25));
        }
        throw Error("Timed out: " + message);
    }
    const legacy = $("system-settings-table");
    function row(id) {
        const node = document.createElement("div"), input = document.createElement("input");
        node.dataset.settingId = id; input.id = id; node.append(input); legacy.append(node);
        return node;
    }
    const platform = row("backend_platform"), theme = row("theme"), unknown = row("third_party_fixture");
    const platformInput = $("backend_platform"), themeInput = $("theme");
    themeInput.value = "legacy-value";
    let events = 0;
    themeInput.addEventListener("change", () => events++);
    const gallery = $("tab-output-gallery");
    gallery.hidden = false;
    const pref = $("experimental-sidebar-setting"), wallSetting = $("tab-settings");
    const policy = await window.EDSettingsPolicy.ready;
    const privileged = fixture === "developer";
    const isolate = fixture === "demo" || fixture === "kiosk";
    assert(policy.canWriteServer === privileged && policy.canPersistBrowser === !isolate, "Session policy distinguishes developer, user, visitor, demo, kiosk");
    assert(document.getElementById("experimental-settings-general").closest("section").hidden && theme.parentElement === legacy, "Legacy settings use original nodes when experimental is off");
    pref.click();
    await until(() => document.querySelector("#experimental-nav-icon-strip #tab-settings"), "Experimental rail present");
    await until(() => theme.closest("#experimental-settings-general"), "Shared rows mounted");
    assert(platform.closest("#experimental-settings-backend") && themeInput === $("theme") && unknown.parentElement === legacy,
           "Actual core controls are classified once; unregistered controls are not guessed");
    const strip = $("experimental-nav-icon-strip"), modes = $("experimental-workflow-menu");
    const cardIds = ["backend", "device", "plugin", "general"];
    for (const mode of ["image", "video", "animation", "text"]) {
        $("experimental-workflow-mode").click();
        await until(() => !modes.hidden, "mode picker");
        modes.querySelector('[data-mode="'+mode+'"]').click();
        await until(() => modes.hidden, "mode picked");
        assert(Math.abs(strip.getBoundingClientRect().bottom - wallSetting.getBoundingClientRect().bottom) <= 2 &&
               gallery.getBoundingClientRect().top < wallSetting.getBoundingClientRect().top,
            "Settings stays below optional Gallery and at the rail bottom for " + mode);
    }
    wallSetting.dispatchEvent(new KeyboardEvent("keydown", {bubbles:true,key:"Enter"}));
    await until(() => document.querySelector('[data-section="tab-settings"] button'), "Settings chooser opened");
    // until only resolves readiness; use the wall's first real nested handle.
    document.querySelector('[data-section="tab-settings"] button').click();
    await until(() => $("tab-content-settings").classList.contains("active"), "Settings opened");
    const drawers = [...document.querySelectorAll(".experimental-settings > details")];
    assert(JSON.stringify(drawers.map(d => d.id.replace("experimental-settings-", ""))) === JSON.stringify(cardIds) &&
           drawers.every(d => d.querySelector("summary").firstChild.matches("i")), "Exactly four icon-first nested settings drawers");
    drawers.filter(drawer=>!drawer.open).forEach(drawer => drawer.querySelector("summary").click());
    await until(() => drawers.every(d=>d.open), "Nestings expanded");
    assert(platform.classList.contains("settings-policy-hidden") === !privileged &&
        $("save-system-settings-btn").classList.contains("settings-policy-hidden") === !privileged,
        "Server controls are unavailable to unauthorized sessions");
    assert(theme.classList.contains("settings-policy-hidden") === isolate, "Demo and kiosk display no writable general preferences");
    if (!isolate) {
        themeInput.value = "experimental-value";
        themeInput.dispatchEvent(new Event("change"));
    }
    $("experimental-nav-toggle").click();
    await until(() => drawers.every(d=>!d.open), "Retract all collapses nested drawers");
    const saved = localStorage.getItem("easyDiffusionNavigationSidebar:v1");
    assert(saved === (isolate ? null : "on"), "Existing layout preference persists in normal sessions only");
    if (isolate) {
        try {window.LocalPluginPreferences.setMasterEnabled(true); throw new Error("Unexpected write");}
        catch (error) {assert(error.message.startsWith("Plugin changes"), "Demo/kiosk refuses plugin preference writes");}
    }
    pref.click();
    await until(() => theme.parentElement === legacy, "Legacy rows restored");
    assert(theme === themeInput.parentElement && themeInput.value === (isolate ? "legacy-value" : "experimental-value")
        && events === (isolate ? 0 : 1) && platformInput === $("backend_platform"), "Values and original legacy listeners survive both layouts");
    return {checks};
})().then(data=>fetch("/result",{method:"POST",body:JSON.stringify(data)}),
          error=>fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--fixture", choices=["developer", "user", "anonymous", "demo", "kiosk"], default="developer")
    args = parser.parse_args()
    # Install test responses before the production scripts issue their permission requests.
    original = harness.SimpleHTTPRequestHandler
    role = 0 if args.fixture == "user" else 1
    anonymous = args.fixture in ("anonymous", "demo")
    auth = dict(authenticated=not anonymous, anonymous=anonymous, demo=args.fixture == "demo",
                user=None if anonymous else dict(access_level=role))

    class FixtureHandler(original):
        def do_GET(self):
            if self.path in ("/auth/status", "/get/app_config"):
                value = auth if self.path == "/auth/status" else {"kiosk_mode": args.fixture == "kiosk"}
                payload = json.dumps(value).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
            else:
                super().do_GET()

    harness.SimpleHTTPRequestHandler = FixtureHandler
    harness.JS = "const fixture=" + json.dumps(args.fixture) + ";\n" + TEST
    for check in harness.run("firefox", args.width):
        print("PASS", check)
