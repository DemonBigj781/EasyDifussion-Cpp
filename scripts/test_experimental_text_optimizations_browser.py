#!/usr/bin/env python3
"""Firefox smoke test for the experimental Text optimization disclosure."""
import argparse

import test_experimental_sidebar_browser as harness

harness.JS = r"""
(async () => {
    const get = id => document.getElementById(id), checks = [];
    const assert = (value, label) => { if (!value) throw Error(label); checks.push(label); };
    const pref = get("experimental-sidebar-setting");
    pref.click();
    get("tab-text-processing").click();
    const api = window.EDTextProcessing, positive = api.open("positive");
    const gear = get("experimental-text-optimization-toggle"), panel = get("experimental-text-optimizations");
    assert(gear && panel && panel.hidden && gear.getAttribute("aria-expanded")==="false", "Gear starts closed");
    gear.click();
    assert(!panel.hidden && gear.getAttribute("aria-controls")===panel.id && gear.getAttribute("aria-expanded")==="true",
           "Gear opens accessible inline panel");
    const tome = get("experimental-text-tome_ratio"), ngms = get("experimental-text-negative_guidance_min_sigma");
    assert(tome.disabled && ngms.disabled && api.getOptimizations().tome_ratio===0, "Unknown capability fails closed");
    const supported = {
        tome_ratio:{available:true,min:0,max:.5,step:.01},
        negative_guidance_min_sigma:{available:true,min:0,step:"any"},
    };
    api.setOptimizationCapabilities(supported);
    assert(!tome.disabled && !ngms.disabled && !ngms.hasAttribute("max"), "Discovered native capability enables controls within actual bounds");
    const change = (node,value) => { node.value=value; node.dispatchEvent(new Event("input",{bubbles:true})); };
    let notified = 0;
    document.addEventListener("ed:experimental-text-optimizations-changed", () => notified++);
    positive.querySelector("button[aria-label^=Add]").click();
    change(positive.querySelector("textarea"),"untouched prompt");
    const {id} = api.listInputs("positive")[0];
    change(tome,"0.15"); change(ngms,"12.5");
    assert(api.getOptimizations().tome_ratio===.15 && api.getOptimizations().negative_guidance_min_sigma===12.5 &&
           notified===2, "Numeric settings are a separate observable request snapshot");
    change(tome,"0.8");
    assert(tome.getAttribute("aria-invalid")==="true" && api.getOptimizations().tome_ratio===0, "Out-of-range value is never submitted");
    change(tome,"0.15");
    panel.dispatchEvent(new KeyboardEvent("keydown",{bubbles:true,key:"Escape"}));
    assert(panel.hidden && document.activeElement===gear, "Escape closes just this panel and restores gear focus");
    api.open("negative");
    document.dispatchEvent(new CustomEvent("ed:workflowchange",{detail:{mode:"video"}}));
    api.setOptimizationCapabilities({tome_ratio:{available:false,reason:"Unsupported test model."},
        negative_guidance_min_sigma:{available:false,reason:"Needs CFG above 1."}});
    assert(tome.value==="0.15" && ngms.value==="12.5" && tome.disabled && ngms.disabled &&
           panel.textContent.includes("Unsupported test model.") && api.getOptimizations().negative_guidance_min_sigma===0,
           "Unsupported model deactivates retained values and explains why");
    api.setOptimizationCapabilities(supported);
    gear.click();
    assert(!panel.hidden && api.getOptimizations().negative_guidance_min_sigma===12.5 &&
           api.getInput(id).text==="untouched prompt", "Compatible mode restores settings without mutating the prompt");
    get("experimental-nav-toggle").click();
    assert(panel.hidden && api.getOptimizations().tome_ratio===.15, "Retract closes panel without losing settings");
    pref.click();
    assert(api.getOptimizations().tome_ratio===0, "Legacy toggle off does not expose experimental settings");
    pref.click();
    assert(api.getOptimizations().tome_ratio===.15, "Re-enable restores the workspace setting");
    for(const owner of ["a","b"]) document.dispatchEvent(new CustomEvent("ed:experimental-owner-changed",{detail:{owner}}));
    assert(api.getOptimizations().tome_ratio===0 && tome.value==="0", "Account switch clears the previous workspace setting");
    return {checks};
})().then(result => fetch("/result",{method:"POST",body:JSON.stringify(result)}),
          error => fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--firefox", default="firefox")
    parser.add_argument("--width", type=int, default=1280)
    args = parser.parse_args()
    for result in harness.run(args.firefox, args.width):
        print("PASS", result)
