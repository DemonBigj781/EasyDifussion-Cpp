"""Exercise the enabled-only Settings bridge with the real Clear VRAM plugin."""
import test_experimental_sidebar_browser as harness

harness.SCRIPTS = ("local-plugin-preferences", "experimental-plugin-settings")
harness.JS = r"""
(async () => {
    const checks = [], $ = id => document.getElementById(id);
    const ok = (test, label) => { if (!test) throw Error(label); checks.push(label); };
    const until = async (fn, label) => {
        for (let i = 0; i < 100; i++) {
            if (fn()) return;
            await new Promise(resolve => setTimeout(resolve, 30));
        }
        throw Error("Timeout: " + label);
    };
    let level = 0, clears = 0;
    const fetchOriginal = window.fetch.bind(window);
    window.fetch = async (path, options) => {
        if (path === "/auth/status") return new Response(JSON.stringify({authenticated: true, user: {access_level: level}}));
        if (path === "/clear-vram" && options.method === "POST") {
            clears++; return new Response(JSON.stringify({message: "Existing action completed"}));
        }
        return fetchOriginal(path, options);
    };
    const legacy = document.createElement("div"), table = document.createElement("div"), mount = document.createElement("div");
    legacy.id = "system-settings"; table.id = "system-settings-table";
    legacy.append(table);
    for (const id of ["system-settings", "system-settings-table"]) $(id)?.remove();
    document.body.append(legacy, mount);
    const preferences = window.LocalPluginPreferences;
    const handle = window.ExperimentalPluginSettings.mount(mount);
    const row = id => mount.querySelector('[data-plugin-configuration="' + id + '"]');
    handle.setActive(true);
    ok(mount.textContent.includes("No enabled plugins"), "Master disabled by default");
    preferences.setMasterEnabled(true);
    preferences.setEnabled("spell-tokenizer", true);
    preferences.setEnabled("clear-vram", true);
    preferences.setEnabled("cpp-gifs", true);
    ok(row("spell-tokenizer") && row("cpp-gifs") && !row("clear-vram"), "Enabled only; user permission gate");
    ok(row("cpp-gifs").textContent.includes("legacy output-format selector"), "Unconverted settings reported honestly");
    const spell = document.createElement("div"), input = document.createElement("input"), tail = document.createElement("div");
    input.type = "checkbox"; input.id = "spell-tokenizer-plugin_duplicate_token_highlight";

    const controls = document.createElement("div"), label = document.createElement("label");
    label.htmlFor = input.id;
    controls.append(input, label);
    spell.append(document.createElement("div"), document.createElement("div"), controls);
    table.append(spell, tail);
    const prompt = spell.cloneNode(true), promptControls = prompt.lastElementChild;
    promptControls.lastElementChild.remove();
    const toggle = document.createElement("div"); toggle.className = "input-toggle";
    toggle.append(promptControls.firstElementChild); promptControls.append(toggle);
    preferences.setEnabled("prompt-assist", true);
    table.append(prompt);
    const params = [
        ["accessibility-improvements", "disable_right_click"],
        ["accessibility-improvements", "contextual_menu_invocation"],
        ["seed-randomizer", "seed_randomizer_behavior"],
        ["disable-source-image-zoom", "disable_source_image_zoom"],
        ["prompt-translator", "prompt_language"],
        ["toggle-spellcheck", "enable_spellcheck"],
    ].map(([plugin, setting]) => {
        preferences.setEnabled(plugin, true);
        const element = document.createElement("div");
        element.dataset.settingId = setting;
        table.append(element);
        return [plugin, element];
    });
    const serverOwned = document.createElement("div");
    serverOwned.dataset.settingId = "prompt_language";
    serverOwned.dataset.saveInAppConfig = "true";
    table.prepend(serverOwned);

    await until(() => row("spell-tokenizer").contains(spell), "late settings");

    ok(row("prompt-assist").contains(prompt) && row("spell-tokenizer").contains(spell), "Shared legacy IDs retain exact plugin ownership");
    ok(params.every(([plugin, element]) => row(plugin).contains(element)) && table.contains(serverOwned),
       "Standalone browser-only parameter rows map exactly; server-saved rows stay in place");
    input.addEventListener("change", () => localStorage.setItem("existing-pref-fixture", String(input.checked)));
    input.click();
    ok(localStorage.getItem("existing-pref-fixture") === "true", "Original control and persistence reused");
    handle.setActive(false);
    ok(table.firstElementChild === serverOwned && spell.nextElementSibling === tail, "Exact legacy position restored");
    level = 1;
    handle.setActive(true);
    await until(() => row("clear-vram"), "developer access");
    await new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = "/plugins/ui/ui_plugin/clear-vram.plugin.js";
        script.onload = resolve; script.onerror = reject;
        document.head.append(script);
    });
    await until(() => row("clear-vram").contains($("clear-vram-settings")), "real Clear VRAM controls");
    $("clear-vram-button").click();
    await until(() => $("clear-vram-status").textContent === "Existing action completed", "existing action");
    ok(clears === 1, "Existing privileged plugin action delegated exactly once");
    document.dispatchEvent(new Event("ed:account-signout-start"));
    ok(!row("clear-vram") && table.contains($("clear-vram-settings")), "Signout fails closed and restores privileged controls");
    preferences.setMasterEnabled(false);
    ok(!row("spell-tokenizer") && table.contains(spell) && preferences.getSelected().has("spell-tokenizer") && input.checked,
       "Suspension preserves disabled preferences and original control");
    handle.destroy();
    ok(!mount.children.length && table.contains(spell), "Unmount restores legacy settings");
    return {checks};
})().then(result => fetch("/result", {method: "POST", body: JSON.stringify(result)}),
          error => fetch("/result", {method: "POST", body: JSON.stringify({error: String(error), stack: error.stack})}));
"""

if __name__ == "__main__":
    for check in harness.run("firefox", 1280):
        print("PASS", check)
