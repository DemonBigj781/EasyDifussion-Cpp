#!/usr/bin/env python3
"""Check that the same Image drawer is shared by every mode in the actual rail."""
import argparse
import test_experimental_sidebar_browser as harness

harness.SCRIPTS = (
    "experimental-storage", "experimental-text-entries", "navigation-sidebar",
    "experimental-floor-core", "latest-generation", "text-processing", "workflow-mode",
    "output-gallery", "experimental-image-drawer", "experimental-generate-references",
)
harness.JS = r"""
(async () => {
    const $ = id => document.getElementById(id), checks = [];
    const ok = (value, name) => { if (!value) throw Error(name); checks.push(name); };
    const until = async (pred, name) => {
        for (let i=0;i<120;i++) {
            const result=pred(); if(result) return result;
            await new Promise(done=>setTimeout(done,25));
        }
        throw Error(name);
    };
    const image = $("tab-image-preparation"), stage = $("tab-content-image-preparation");
    const menu = $("experimental-workflow-menu"), picker = $("experimental-workflow-mode");
    const preference = $("experimental-sidebar-setting");
    ok(image.hidden && !stage.classList.contains("active") && $("experimental-left-sidebar").hidden,"Default legacy layout has no Image bookmark");
    preference.click();
    await until(()=>image.hasAttribute("tabindex"),"Image keyboard bookmark became available");
    const canvas = document.createElement("canvas");
    canvas.width=2; canvas.height=2;
    const blob = await new Promise(resolve=>canvas.toBlob(resolve, "image/png"));
    if (!window.EDExperimentalImage?.load) throw Error("Image API did not load");
    await window.EDExperimentalStorage.owner();
    await window.EDExperimentalImage.load({id:"image-test",blob,name:"small.png"});
    const registry=window.EDExperimentalGenerate;
    registry.bind("image","source",{kind:"image",id:"image-test"});
    for (const mode of ["image","video","animation","text"]) {
        picker.click();
        const option = await until(()=>!menu.hidden && menu.querySelector('[data-mode="'+mode+'"]'), "choose "+mode);
        option.click();
        await until(()=>menu.hidden,"output selector closed");
        ok(!image.hidden && !$("tab-text-processing").hidden,"Universal Image and Text in "+mode);
        image.dispatchEvent(new KeyboardEvent("keydown",{bubbles:true,key:"Enter"}));
        await until(()=>stage.classList.contains("active"),"bookmark opened the Image drawer");
        ok($("experimental-image-drawer").textContent.includes("small.png"),"Existing prepared image preserved in "+mode);
        $("experimental-nav-toggle").click();
        await until(()=>!stage.classList.contains("active"),"retracting Image returned to floor");
    }
    ok(registry.inspect("image")[0].status==="ready","Generate reference stays bound across mode changes");
    preference.click();
    ok(image.hidden && !$("container").classList.contains("experimental-sidebar-enabled"),"Legacy toggle restores navigation");
    return {checks};
})().then(result=>fetch("/result",{method:"POST",body:JSON.stringify(result)}),
          error=>fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""
if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--width", type=int, default=1280)
    args=cli.parse_args()
    for name in harness.run("firefox", args.width):
        print("PASS",name)
