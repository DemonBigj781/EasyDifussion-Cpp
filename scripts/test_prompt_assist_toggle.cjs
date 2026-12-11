const assert = require("node:assert/strict");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");
(async () => {
    const browser = await chromium.launch({headless: true,
        ...(process.env.CHROMIUM_PATH ? {executablePath: process.env.CHROMIUM_PATH} : {})});
    try {
        const context = await browser.newContext();
        await context.route("**/*", route => route.request().method() === "GET" ? route.continue() : route.abort());
        const page = await context.newPage();
        const origin = process.env.PROMPT_TEST_URL || "http://127.0.0.1:10000";
        await page.goto(origin + "/");
        const toggle = page.locator('[data-optional-plugin-id="prompt-assist"]');
        await page.locator("#tab-plugin").click();
        await toggle.waitFor({timeout: 5000});
        assert.equal(await toggle.isChecked(), false);
        await toggle.check();
        for (const route of ["/"]) {
            await page.goto(origin + route);
            await page.waitForSelector("#spell-tokenizer-plugin-token-counter", {state: "attached"});
            assert.equal(await page.locator("#spell-tokenizer-plugin-token-counter").count(), 1);
            await page.fill("#prompt", "a blue cup on a table");
            assert.ok(Number(await page.locator("#spell-tokenizer-plugin-token-counter").innerText()) > 0);
        }
        await page.goto(origin + "/");
        await page.locator("#tab-plugin").click();
        await toggle.uncheck();
        for (const route of ["/"]) {
            await page.goto(origin + route);
            await page.waitForSelector("#tab-plugin");
            assert.equal(await page.locator("#spell-tokenizer-plugin-token-counter").count(), 0);
        }
        console.log("PASS: shared prompt-assistance toggle is opt-in, activates once in the interface, and stays off after reload");
    } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
