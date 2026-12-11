const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const root = process.env.IP_UI_SOURCE || path.resolve(__dirname, "..");
const read = file => fs.readFileSync(path.join(root, file), "utf8");
const models = [
    {model: "Anima/base", tags: ["stable-diffusion", "anima"]},
    {model: "Anima/character", tags: ["ip-adapter", "ip_adapter_anima", "ip_adapter_embedding_768"]},
    {model: "siglip2", tags: ["clip-vision", "siglip2_base_patch16_512", "clip_hidden_768", "clip_projection_0"]},
    {model: "wrong-clip", tags: ["clip-vision", "clip_hidden_768", "clip_projection_768"]},
];
const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Y9ZQmcAAAAASUVORK5CYII=", "base64");
(async () => {
    const browser = await chromium.launch({headless: true, chromiumSandbox: true,
        ...(process.env.CHROMIUM_PATH ? {executablePath: process.env.CHROMIUM_PATH} : {})});
    try {
        const context = await browser.newContext({viewport: {width: 1280, height: 960}});
        const errors = [];
        await context.route("**/*", route => route.fulfill({contentType: "text/html", body: '<div><input id="stable_diffusion_model" data-path="Anima/base"><div id="editor-settings"></div></div>'}));
        const legacy = await context.newPage();
        legacy.on("pageerror", error => errors.push(error.message));
        await legacy.goto("http://anima-test.invalid/");
        await legacy.addScriptTag({content: read("ui/media/js/utils.js")});
        await legacy.addScriptTag({content: read("ui/media/js/searchable-models.js")});
        const html = read("ui/plugins/ui/controlnet_plugin/ip-adapter.plugin.html");
        await legacy.evaluate(({models, html}) => {
            document.body.innerHTML = '<div class="app-shell"><input id="stable_diffusion_model" data-path="Anima/base"><div id="editor-settings"></div></div>';
            window.PLUGINS = {TASK_CREATE: [], IMAGE_INFO_BUTTONS: []};
            modelsDB = Object.fromEntries(["stable-diffusion", "ip-adapter", "clip-vision"].map(type =>
                [type, Object.fromEntries(models.filter(m => m.tags.includes(type)).map(m => [m.model, m]))]));
            modelsOptions = Object.fromEntries(["stable-diffusion", "ip-adapter", "clip-vision"].map(type =>
                [type, buildTree(models.filter(m => m.tags.includes(type)))]));
            window.loadRequiredPluginHTML = () => html;
            window.testIPWarnings = [];
            window.showToast = message => window.testIPWarnings.push(message);
            const saved = JSON.parse(localStorage.getItem("easy-diffusion-native-ip-adapter-v1") || "{}");
            localStorage.setItem("easy-diffusion-native-ip-adapter-v1", JSON.stringify({...saved, enabled: true}));
        }, {models, html});
        await legacy.addScriptTag({content: read("ui/media/js/ip-adapter-compatibility.js")});
        await legacy.addScriptTag({content: read("ui/plugins/ui/controlnet_plugin/ip-adapter.plugin.js")});
        await legacy.waitForFunction(() => document.getElementById("ip-adapter-clip").dataset.path === "siglip2");
        assert.equal(await legacy.locator("#ip-adapter-enabled").isChecked(), false, "Reload must not enable an adapter without its reference image");
        await legacy.locator("#ip-adapter-enabled").check();
        const incomplete = await legacy.evaluate(() => {const event = {reqBody: {}}; PLUGINS.TASK_CREATE[0](event); return event.reqBody;});
        assert.equal(incomplete.ip_adapter_model, "Anima/character", "An incomplete requested adapter must reach the backend validation, not silently disappear");
        assert.equal(incomplete.ip_adapter_image, null);
        await legacy.locator("#ip-adapter-image-input").setInputFiles({name: "reference.png", mimeType: "image/png", buffer: png});
        await legacy.waitForFunction(() => document.getElementById("ip-adapter-enabled").checked);
        const payload = await legacy.evaluate(() => {const event = {reqBody: {}}; PLUGINS.TASK_CREATE[0](event); return event.reqBody;});
        assert.equal(payload.ip_adapter_model, "Anima/character");
        assert.equal(payload.ip_adapter_clip_vision, "siglip2");
        assert.ok(payload.ip_adapter_image.startsWith("data:image/png;base64,"));
        await legacy.fill("#ip-adapter-strength", "0");
        assert.equal(await legacy.evaluate(() => {const event = {reqBody: {}}; PLUGINS.TASK_CREATE[0](event); return event.reqBody.ip_adapter_strength;}), 0);
        await legacy.fill("#ip-adapter-start", "80");
        await legacy.fill("#ip-adapter-end", "20");
        const range = await legacy.evaluate(() => {const event = {reqBody: {}}; PLUGINS.TASK_CREATE[0](event); return event.reqBody;});
        assert.equal(range.ip_adapter_start_percent, 20);
        assert.equal(range.ip_adapter_end_percent, 80);
        await legacy.click("#ip-adapter-image-clear");
        assert.deepEqual(await legacy.evaluate(() => {const event = {reqBody: {}}; PLUGINS.TASK_CREATE[0](event); return event.reqBody;}), {});
        assert.deepEqual(errors, []);

        console.log("PASS: Legacy adapter payload, compatible vision selection, missing reference, clear/disable; no live backend mutations.");
    } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
