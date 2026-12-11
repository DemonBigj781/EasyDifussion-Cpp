const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const source = path.join(__dirname, "../ui/media/js/local-plugin-preferences.js");
assert.ok(fs.existsSync(source), "A shared plugin preference/catalog implementation is required");
const storage = new Map(), events = [];
const attributes = new Set();
const window = {addEventListener() {}, dispatchEvent(event) { events.push(event); }};
const context = vm.createContext({window, console, Set, Map,
    document: {querySelectorAll: () => [],
        createElement: () => ({}), head: {append() {}},
        documentElement: {toggleAttribute(name, force) { if (force) attributes.add(name); else attributes.delete(name); }}},
    localStorage: {getItem: key => storage.get(key) ?? null, setItem: (key, value) => storage.set(key, value)},
    CustomEvent: class {constructor(type, options) {this.type = type; this.detail = options?.detail;}},
});
vm.runInContext(fs.readFileSync(source, "utf8"), context);
const preferences = window.LocalPluginPreferences;
assert.equal(preferences.storageKey, "easy-diffusion-enabled-local-plugins-v1");
const ids = preferences.catalog.map(plugin => plugin.id);
assert.equal(new Set(ids).size, ids.length, "Plugin IDs must be unique");
assert.ok(ids.includes("cpp-gifs") && ids.includes("prompt-assist"));
assert.equal(preferences.isMasterEnabled(), false);
assert.equal(preferences.getEnabled().size, 0);
assert.equal(attributes.has("data-image-modifiers-hidden"), true);
preferences.setMasterEnabled(true);
assert.equal(preferences.getEnabled().size, 0, "Enabling master must not select default plugins");
preferences.setEnabled("image-modifiers", true);
assert.equal(attributes.has("data-image-modifiers-hidden"), false);
preferences.setMasterEnabled(false);
assert.equal(attributes.has("data-image-modifiers-hidden"), true);
assert.equal(preferences.getEnabled().size, 0);
assert.ok(preferences.getSelected().has("image-modifiers"), "Master off must retain selections");
preferences.setMasterEnabled(true);
assert.equal(preferences.isEnabled("image-modifiers"), true);
preferences.saveEnabled(new Set());
assert.equal(preferences.getEnabled().size, 0, "Explicitly disabling all plugins must persist");
preferences.setEnabled("toggle-spellcheck", true);
assert.ok(preferences.isEnabled("toggle-spellcheck"));
preferences.setEnabled("toggle-spellcheck", false);
assert.equal(preferences.isEnabled("toggle-spellcheck"), false);
assert.throws(() => preferences.setEnabled("unknown-plugin", true), /Unknown plugin/);
storage.set(preferences.storageKey, JSON.stringify(["animate", "not-installed"]));
assert.deepEqual([...preferences.getEnabled()], ["animate"], "Do not auto-add previously default plugins");
assert.ok(events.some(event => event.type === "local-plugin-preferences-changed"));
console.log("PASS: all optional plugins default off, explicit choices survive master off, no default injection");
