#!/usr/bin/env python3
"""Exercise the production Desired Output picker in Firefox without invoking inference."""
import argparse
import test_experimental_sidebar_browser as harness

harness.JS = r"""
(async () => {
    const $=id=>document.getElementById(id), checks=[];
    const ok=(pass,name)=>{if(!pass) throw Error(name); checks.push(name);};
    async function wait(fn,label) {
        for(let i=0;i<120;i++){
            if(fn()) return;
            await new Promise(r=>setTimeout(r,25));
        }
        throw Error(label);
    }
    const pref=$("experimental-sidebar-setting"), sidebar=$("experimental-left-sidebar"), tabs=$("tab-container");
    const picker=$("experimental-workflow-mode"), menu=$("experimental-workflow-menu");
    const $std=id=>menu.querySelector('[data-mode="'+id+'"]');
    const $adv=id=>menu.querySelector('[data-advanced-mode="'+id+'"]');
    const $lock=id=>menu.querySelector('[data-lock-mode="'+id+'"]');
    const toggle=menu.querySelector('[role=menuitemcheckbox]');
    const visible=node=>!node.closest("[hidden]") && !!node.getClientRects().length;
    const context=()=>window.EasyDiffusionWorkflow.getContext();
    const advanced=()=>window.EDExperimentalAdvancedModes.getMode();
    const selection=()=>window.EDExperimentalAdvancedModes.getSelection();
    const visual=()=>[...tabs.children].filter(x=>visible(x)).map(x=>x.id).join(",");
    const V="video-to-video", A="animation-to-animation";
    if (location.hash === "#fresh-part5-test") {
        if (!pref.checked) pref.click();
        picker.click();
        const hiddenByDefault = toggle.getAttribute("aria-checked") === "false" && $adv(V).parentElement.hidden;
        toggle.click();
        parent.postMessage({part5Fresh: hiddenByDefault && $adv(V).disabled && $adv(A).disabled}, location.origin);
        return null;
    }
    let events=0;
    document.addEventListener("ed:workflowchange",()=>events++);
    async function open(){
        picker.click();
        await wait(()=>!menu.hidden && picker.getAttribute("aria-expanded")==="true","menu opens");
    }
    const closed=()=>wait(()=>menu.hidden,"menu closes");
    ok(sidebar.hidden,"Legacy defaults to original navigation");
    pref.click();
    await open();
    ok(toggle.getAttribute("aria-checked")==="false" && !visible($adv(V)),"Advanced is off at startup");
    const outputPairs={image:"image-editing",video:V,animation:A,text:"text-inferencing"};
    ok(Object.keys(outputPairs).every(id=>visible($std(id))),"All standard modes remain available");
    toggle.click();
    ok(Object.entries(outputPairs).every(([id,more])=>visible($adv(more)) &&
        $std(id).nextElementSibling.nextElementSibling===$adv(more).parentNode),"Advanced options sit beside their corresponding modes");
    ok($adv(V).disabled && $adv(A).disabled,"Both placeholders start locked");
    toggle.focus();
    toggle.dispatchEvent(new KeyboardEvent("keydown",{key:"End",bubbles:true}));
    ok(document.activeElement===$adv("text-inferencing"),"Keyboard navigation includes advanced options");
    let before=events;
    $adv(V).click();
    ok(events===before && selection()==="image","Locked option cannot select or change the workflow");
    $adv("text-inferencing").click(); await closed();
    ok(context().mode==="text" && advanced()==="text-inferencing","Text Inferencing activates its companion drawer context");
    await open(); $adv("image-editing").click(); await closed();
    ok(context().mode==="image" && advanced()==="image-editing","Image Editing activates its companion drawer context");
    await open(); $std("animation").click(); await closed();
    ok(context().mode==="animation" && advanced()===null,"Standard selection clears advanced editing");
    const current=JSON.stringify(context()), wall=visual();
    await open(); before=events;
    $lock(V).click();
    ok(!$adv(V).disabled && $adv(A).disabled,"Unlocks only the requested placeholder");
    $adv(V).click(); await closed();
    ok(selection()===V && advanced()===null && JSON.stringify(context())===current &&
        wall===visual() && events===before,"Selecting the placeholder changes neither wall nor operational workflow");
    await open();
    $lock(V).click();
    ok($adv(V).disabled && selection()==="animation" && events===before,"Relock clears only the placeholder selection");
    $lock(A).click();
    $adv(A).click(); await closed();
    ok(selection()===A && context().mode==="animation" && events===before,"Second placeholder can also be selected without a workflow event");
    ok(sessionStorage.getItem("easyDiffusionWorkflowMode:v1")==="animation" &&
        !Object.keys(sessionStorage).some(k=>/advanced|unlock/.test(k)),"No advanced or unlock state persisted");
    await open();
    toggle.click();
    ok(!visible($adv(A)) && selection()==="animation","Turning Advanced off preserves the standard workflow");
    toggle.click();
    ok(!$adv(A).disabled && $adv(V).disabled,"Unlock persists across the toggle during the same page session");
    document.dispatchEvent(new CustomEvent("ed:experimental-owner-changed",{detail:{owner:"first"}}));
    document.dispatchEvent(new CustomEvent("ed:experimental-owner-changed",{detail:{owner:"second"}}));
    await closed();
    await open();
    ok(toggle.getAttribute("aria-checked")==="false","New owner resets Advanced to off");
    toggle.click();
    ok($adv(V).disabled && $adv(A).disabled,"New owner restores both locks");
    $lock(V).click();
    const child=document.createElement("iframe");
    child.hidden=true;
    const fresh=new Promise((resolve,reject)=>{
        const timer=setTimeout(()=>{ window.removeEventListener("message", receive); reject(Error("fresh session did not load")); },5000);
        function receive(event) {
            if(event.origin!==location.origin || event.source!==child.contentWindow || !Object.hasOwn(event.data || {},"part5Fresh")) return;
            clearTimeout(timer);
            window.removeEventListener("message",receive);
            resolve(event.data.part5Fresh);
        }
        window.addEventListener("message",receive);
    });
    child.src="/index.html#fresh-part5-test";
    document.body.append(child);
    ok(await fresh,"A new document starts with Advanced off and both placeholders locked");
    child.remove();
    pref.click();
    ok(sidebar.hidden && !visible(toggle),"No Advanced surfaces exposed in Legacy");
    return {checks};
})().then(data=>data && fetch("/result",{method:"POST",body:JSON.stringify(data)}),
          error=>fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""
if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--width", type=int, default=1280)
    opts = cli.parse_args()
    for name in harness.run("firefox", opts.width):
        print("PASS", name)
