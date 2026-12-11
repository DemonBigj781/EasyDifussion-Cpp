#!/usr/bin/env python3
"""Firefox smoke test for Text inventory and explicit WD handoff.

Uses a scoped storage double; the server's auth and persistence have separate tests.
Run from any directory with Python 3 and Firefox available.
"""
import argparse

import test_experimental_sidebar_browser as harness

harness.JS = r"""
(async () => {
    const one = id => document.getElementById(id), checks=[];
    const assert = (value,label) => { if (!value) throw Error(label); checks.push(label); };
    async function wait(fn) {
        for (let i=0;i<100;i++) { const item=fn(); if(item) return item; await new Promise(r=>setTimeout(r,25)); }
        throw Error("Timed out waiting for modal state");
    }
    const accounts = new Map([["a", []], ["b", []]]);
    let account = "a", deferredList;
    window.EDExperimentalStorage = {
        async owner() { return account; },
        async list() {
            if(!account) throw Error("no owner");
            const snapshot = accounts.get(account).map(item=>JSON.parse(JSON.stringify(item)));
            if (deferredList) await deferredList;
            return snapshot;
        },
        async put(_,record) {
            if(!account) throw Error("no owner");
            accounts.get(account).push(JSON.parse(JSON.stringify(record)));
        },
    };
    one("experimental-sidebar-setting").click();
    await wait(()=>one("container").classList.contains("experimental-sidebar-enabled"));
    const dialog=one("experimental-text-inventory"), tab=one("tab-text-processing");
    tab.click();
    const positive = window.EDTextProcessing.open("positive");
    const other = window.EDTextProcessing.open("negative");
    const entry = (panel,value) => {
        panel.querySelector('button[aria-label^=Add]').click();
        const input=[...panel.querySelectorAll('textarea')].at(-1);
        input.value=value;
        input.dispatchEvent(new Event('input',{bubbles:true}));
        return input;
    };
    entry(other,"untouched");
    const otherId=window.EDTextProcessing.listInputs("negative")[0].id;
    window.EDTextProcessing.open("positive");
    const a=entry(positive,"first"), b=entry(positive,"second");
    const oldIds=window.EDTextProcessing.listInputs("positive").map(x=>x.id);
    const like = (root, label) => root.querySelector('[aria-label="'+label+'"]');
    const hide = () => wait(()=>!dialog.open && !dialog.children.length);
    const save = async (node, title) => {
        node.click();
        assert(dialog.matches(":modal"),"Real modal activated for "+title);
        one("exp-text-save-name").value=title;
        like(dialog,"Save to text inventory").click();
        await hide();
    };
    await save(like(a.closest("li"),"Save individual entry"), "single");
    like(b.closest("li"),"Include entry in saved set").click();
    like(a.closest("li"),"Include entry in saved set").click();
    await save(like(positive,"Save selected text as a set"), "ordered");
    assert(accounts.get("a")[0].entries.join(",")==="first" &&
        accounts.get("a")[1].entries.join(",")==="first,second","Individual and set snapshots preserve boundaries and display order");
    const load = async (title,op) => {
        like(positive,"Open Positive Prompt inventory").click();
        const label = await wait(()=>[...dialog.querySelectorAll("label")].find(el=>el.querySelector("strong")?.textContent.startsWith(title)));
        assert(dialog.matches(":modal"),"Inventory opened above workspace");
        label.querySelector("input").click();
        like(dialog,op+" saved text").click();
        await hide();
    };
    await load("ordered","Prepend");
    assert(window.EDTextProcessing.listInputs("positive").map(x=>x.text).join(",")==="first,second,first,second" &&
        window.EDTextProcessing.getInput(oldIds[0]).text==="first","Prepend preserves original IDs");
    await load("single","Append");
    assert(window.EDTextProcessing.listInputs("positive").at(-1).text==="first" &&
        window.EDTextProcessing.getInput(oldIds[1]).text==="second","Append preserves original IDs");
    await load("ordered","Overwrite");
    assert(oldIds.every(id=>window.EDTextProcessing.getInput(id)===null) &&
        window.EDTextProcessing.getInput(otherId).text==="untouched" &&
        window.EDTextProcessing.listInputs("positive").length===2,"Overwrite invalidates only replaced references");
    const wd=window.EDTextProcessing.requestInsertion("tag1, tag2","append");
    const apply=like(dialog,"Append generated text");
    assert(apply.disabled,"WD transfer has no preselected target");
    const destination=like(dialog,"Destination Text drawer");
    destination.value="negative";
    destination.dispatchEvent(new Event("change",{bubbles:true}));
    apply.click();
    assert(await wd && window.EDTextProcessing.listInputs("negative").at(-1).text==="tag1, tag2","WD transfer takes explicit destination");
    await hide();
    const cancelled=window.EDTextProcessing.requestInsertion("unchanged","overwrite");
    like(dialog,"Close dialog without applying changes").click();
    assert(await cancelled===false && window.EDTextProcessing.getInput(otherId),"Cancelled WD transfer does not change drafts");
    like(other,"Open Negative Prompt inventory").click();
    const filter=await wait(()=>{
        const control=like(dialog,"Filter by originating drawer");
        return control && !control.disabled && control;
    });
    assert(!dialog.textContent.includes("ordered"),"Inventory defaults to the active role");
    filter.value="all"; filter.dispatchEvent(new Event("change",{bubbles:true}));
    assert(dialog.textContent.includes("ordered"),"All drawers reveals reusable saved sets");
    like(dialog,"Close dialog without applying changes").click();
    await hide();

    account="a";
    document.dispatchEvent(new CustomEvent("ed:experimental-owner-changed",{detail:{owner:account}}));
    let finishList;
    deferredList=new Promise(resolve=>{finishList=resolve});
    like(positive,"Open Positive Prompt inventory").click();
    await Promise.resolve(); await Promise.resolve();
    account="b";
    document.dispatchEvent(new CustomEvent("ed:experimental-owner-changed",{detail:{owner:account}}));
    finishList(); deferredList=null;
    await hide();
    assert(window.EDTextProcessing.listInputs("positive").length===0 &&
        window.EDTextProcessing.listInputs("negative").length===0,"Account switch closes pending modal and clears the previous workspace");
    like(positive,"Open Positive Prompt inventory").click();
    await wait(()=>dialog.textContent.includes("No saved text"));
    assert(!dialog.textContent.includes("ordered"),"Other account saved data not shown");
    like(dialog,"Close dialog without applying changes").click();
    await hide();
    one("experimental-sidebar-setting").click();
    assert(!one("container").classList.contains("experimental-sidebar-enabled") &&
        await window.EDTextProcessing.requestInsertion("x","append")===false,"Legacy layout cannot open experimental inventory");
    return {checks};
})().then(result => fetch("/result",{method:"POST",body:JSON.stringify(result)}),
          error => fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--firefox", default="firefox")
    parser.add_argument("--width", default=1280, type=int)
    args = parser.parse_args()
    for result in harness.run(args.firefox, args.width):
        print("PASS", result)
