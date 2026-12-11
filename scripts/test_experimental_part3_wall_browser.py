#!/usr/bin/env python3
"""Verify the fixed experimental wall and restore the legacy navigation unchanged."""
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
    const layout = ["tab-text-processing","tab-image-preparation","tab-experimental-generate","tab-experimental-plugins","tab-settings"];
    const preference = $("experimental-sidebar-setting"), sidebar=$("experimental-left-sidebar"), tabs=$("tab-container");
    const toolbar=$("experimental-nav-toolbar"), menu=$("experimental-workflow-menu");
    const current=()=>[...tabs.children].filter(x=>!x.hidden&&getComputedStyle(x).display!=="none").map(x=>x.id);
    const open=tab=>tab.dispatchEvent(new KeyboardEvent("keydown",{bubbles:true,key:"Enter"}));
    const legacy=document.createElement("span");
    legacy.id="tab-legacy-plugin-fixture";
    legacy.className="tab";
    const panel=document.createElement("section");
    panel.id="tab-content-legacy-plugin-fixture";
    panel.className="tab-content";
    tabs.append(legacy); $("tab-content-wrapper").append(panel); linkTabContents(legacy);
    const legacyOrder=current();
    ok(sidebar.hidden && tabs.parentNode.id==="top-nav" && legacyOrder.includes(legacy.id),"Legacy tabs at startup");
    preference.click();
    await wait(()=>$(layout[0]).hasAttribute("tabindex"),"Keyboard navigation ready");
    ok(toolbar.children[0].id==="experimental-nav-toggle" && toolbar.children[1].id==="experimental-workflow-mode",
       "Retract All and Desired Output remain the first two bookmarks");
    for(const mode of ["image","video","animation","text"]){
        $("experimental-workflow-mode").click();
        await wait(()=>!menu.hidden,"Open desired output");
        menu.querySelector('[data-mode="'+mode+'"]').click();
        await wait(()=>menu.hidden,"Close desired output");
        ok(JSON.stringify(current().slice(0,layout.length))===JSON.stringify(layout),"Primary wall order in "+mode);
        ok(!current().includes(legacy.id)&&!current().includes("tab-main"),"No duplicate Generate or unconverted plugin drawer in "+mode);
    }
    const generate=$(layout[2]), plugins=$(layout[3]);
    open(generate);
    await wait(()=>$("tab-content-experimental-generate").classList.contains("active"),"Generate opened");
    open(plugins);
    await wait(()=>$("tab-content-experimental-plugins").classList.contains("active"),"Plugins opened");
    $("experimental-nav-toggle").click();
    await wait(()=>$("tab-latest-generation").classList.contains("active"),"Retract returns to floor");
    open(plugins);
    await wait(()=>$("tab-content-experimental-plugins").classList.contains("active"),"Plugins reopens");
    preference.click();
    ok(sidebar.hidden && tabs.parentNode.id==="top-nav","Toggle restores legacy navigation");
    ok(JSON.stringify(current())===JSON.stringify(legacyOrder),"Legacy ordering and plugin bookmark are unchanged");
    legacy.click();
    ok(panel.classList.contains("active"),"Legacy plugin remains functional");
    return {checks};
})().then(data=>fetch("/result",{method:"POST",body:JSON.stringify(data)}),
          error=>fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""
if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--width", type=int, default=1280)
    opts = cli.parse_args()
    for name in harness.run("firefox", opts.width):
        print("PASS", name)
