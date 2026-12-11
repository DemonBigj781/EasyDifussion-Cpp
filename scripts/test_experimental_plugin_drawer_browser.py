"""Use the real registry and preference/loader logic, with isolated script IO and auth."""
import argparse
import test_experimental_sidebar_browser as harness

harness.SCRIPTS = ("navigation-sidebar", "workflow-mode")
harness.JS = r"""
(async () => {
    const $ = id => document.getElementById(id), checks = [];
    const ok = (condition, label) => { if (!condition) throw Error(label); checks.push(label); };
    async function until(fn) {
        for (let i=0;i<100;i++) { if (fn()) return; await new Promise(r=>setTimeout(r,30)); }
        throw Error("Timed out waiting for plugin drawer");
    }
    let auth={authenticated:true,user:{access_level:0}};
    const nativeFetch=window.fetch.bind(window);
    window.fetch=(url,options)=>url==="/auth/status" ? Promise.resolve(new Response(JSON.stringify(auth))) :
        (url==="/get/ui_plugins" || url.startsWith("/get/ui_plugins?")) ? Promise.resolve(new Response(JSON.stringify([
            "/plugins/user/fixture-installed.plugin.js", "/plugins/core/perchance-gallery.tab.plugin.js",
            "/plugins/core/ui_plugin/settings.tab.plugin.js", "https://external.invalid/not-an-install.plugin.js"
        ]))) : nativeFetch(url,options);
    window.ServiceContainer=class {};
    window.loadRequiredPluginHTML=()=>'<input class="optional-ui-plugin-filter">';
    const source = name => new Promise((resolve,reject)=>{
        const script=document.createElement("script"); script.src="/media/js/"+name+".js";
        script.onload=resolve; script.onerror=reject; document.head.appendChild(script);
    });
    const legacyEditor=document.createElement("span"); legacyEditor.id="tab-image-editor-page";
    $("tab-container").append(legacyEditor);
    await source("local-plugin-preferences");
    await source("plugins");
    let loaded=[];
    loadScript=async url=>loaded.push(url);
    await loadFirstLoadUITabs();
    await loadRequiredUIPlugins();
    await source("experimental-plugin-drawer");
    const mount=$("experimental-plugin-drawer"), panel=mount.closest(".tab-content");
    const prefs=window.LocalPluginPreferences, master=mount.querySelector('[role=switch]');
    const item=id=>mount.querySelector('[data-optional-plugin-id="'+id+'"]');
    const status=id=>mount.querySelector('[data-optional-plugin-status="'+id+'"]');
    $("experimental-sidebar-setting").click();
    const bookmark=$("tab-experimental-plugins");
    bookmark.dispatchEvent(new KeyboardEvent("keydown",{bubbles:true,key:"Enter"}));
    await until(()=>panel.classList.contains("active"));
    await until(()=>mount.textContent.includes("fixture-installed.plugin.js"));
    const visual=["tab-text-processing","tab-image-preparation","tab-experimental-generate","tab-experimental-plugins","tab-settings"];
    const tabIds=[...$("tab-container").children].filter(x=>visual.includes(x.id)).map(x=>x.id);
    ok(tabIds.join()===visual.join(),"Plugins follows Generate and precedes Settings");
    ok(!master.checked && item("cpp-gifs").disabled && !$("tab-plugin"),"Placeholder visible even while legacy master is off");
    ok(mount.querySelectorAll(".optional-ui-plugin-row").length===prefs.catalog.length,"Registry listing covers all optional entries");
    ok(!mount.textContent.includes("external.invalid") &&
        mount.textContent.includes("No activation control") && mount.textContent.includes("Awaiting experimental conversion"),"Discovery metadata is labelled and no remote script is listed");
    ok(mount.textContent.split("fixture-installed.plugin.js").length===2,"Unmanaged installed entries are shown once");
    const search=mount.querySelector('input[type=search]');
    search.value="fixture-installed"; search.dispatchEvent(new Event("input"));
    ok(item("cpp-gifs").closest(".optional-ui-plugin-row").hidden,"Search covers optional and discovered records");
    search.value=""; search.dispatchEvent(new Event("input"));
    const startup=loaded.length;
    master.click();
    ok($("enable-optional-ui-plugins").checked && !item("cpp-gifs").disabled && loaded.length===startup,"Same master updates legacy and does not opt in by default");
    ok(item("online-model-browser").disabled && item("clear-vram").disabled,"Regular account cannot enable restricted plugin controls");
    item("online-model-browser").checked=true;
    item("online-model-browser").dispatchEvent(new Event("change"));
    ok(!prefs.getSelected().has("online-model-browser") && !item("online-model-browser").checked,"Blocked change does not alter existing preferences");
    item("cpp-gifs").click();
    await until(()=>status("cpp-gifs").textContent==="loaded");
    ok(loaded.slice(startup).map(x=>x.split("/").at(-1)).join()==="gif.js,mads-gifs-cpp.plugin.js","Enable delegates to the real loader and dependencies only");
    ok(document.querySelector('#plugin-manager [data-optional-plugin-id="cpp-gifs"]').checked,"Legacy checkbox mirrors the browser setting");
    master.click();
    ok(item("cpp-gifs").disabled && prefs.getSelected().has("cpp-gifs") && !prefs.isEnabled("cpp-gifs"),"Master suspension preserves selections");
    master.click();
    await until(()=>status("cpp-gifs").textContent==="loaded");
    item("cpp-gifs").click();
    await until(()=>status("cpp-gifs").textContent==="disabled after reload");
    ok(!prefs.isEnabled("cpp-gifs") && !JSON.parse(localStorage.getItem(prefs.storageKey)).includes("cpp-gifs"),"Individual disable persisted with legacy reload notice");
    auth={authenticated:true,user:{access_level:2}};
    document.dispatchEvent(new CustomEvent("ed:experimental-owner-changed",{detail:{owner:"2"}}));
    await until(()=>!item("clear-vram").disabled);
    document.dispatchEvent(new Event("ed:account-signout-start"));
    ok(item("clear-vram").disabled,"Role-gated controls fail closed immediately on sign-out");
    $("experimental-sidebar-setting").click();
    ok(!$("tab-plugin")?.hidden && bookmark.hidden,"Legacy plugin manager remains intact outside experimental mode");
    return {checks};
})().then(result=>fetch("/result",{method:"POST",body:JSON.stringify(result)}),
          error=>fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""
if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--width",type=int,default=1280)
    args=parser.parse_args()
    for result in harness.run("firefox",args.width):
        print("PASS",result)
