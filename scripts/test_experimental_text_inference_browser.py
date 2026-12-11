#!/usr/bin/env python3
"""Firefox tests for per-entry text inference using the production UI scripts."""
import argparse

import test_experimental_sidebar_browser as harness

harness.JS = r"""
(async () => {
    const get=id=>document.getElementById(id), checks=[];
    const assert=(value,label)=>{if(!value) throw Error(label); checks.push(label);};
    const wait=async fn=>{ for(let i=0;i<100;i++) {
      const found=fn(); if(found) return found; await new Promise(resolve=>setTimeout(resolve,25));
    } throw Error("Timeout waiting for text editing state"); };
    const change=(input,value,event="input")=>{
        input.value=value; input.dispatchEvent(new Event(event,{bubbles:true}));
    };
    const mode=value=>document.dispatchEvent(new CustomEvent("ed:experimental-advanced-mode",{detail:{mode:value}}));
    get("experimental-sidebar-setting").click();
    get("tab-text-processing").click();
    const api=window.EDTextProcessing, panel=api.open("positive");
    const add=()=>{panel.querySelector("button[aria-label^=Add]").click(); return [...panel.querySelectorAll("li")].at(-1);};
    const first=add(), second=add(), firstInput=first.querySelector("textarea"), secondInput=second.querySelector("textarea");
    const btn=(node,label)=>node.querySelector('[aria-label="'+label+'"]');
    const firstId=first.dataset.entryId, secondId=second.dataset.entryId;
    change(firstInput,"Original");
    change(firstInput,"Manual");
    change(secondInput,"Second entry");
    assert(!btn(first,"Submit edit instruction"),"Standard mode has no inference submission");
    mode("text-inferencing");
    btn(first,"Show or hide edit instruction").click();
    assert(btn(first,"Submit edit instruction").hidden,"Submit hidden while instruction is empty");
    const firstInstruction=get("ed-text-instruction-"+firstId);
    change(firstInstruction,"Improve punctuation.");
    const submit=btn(first,"Submit edit instruction");
    assert(!submit.hidden && submit.disabled,"Instruction reveals Submit, but missing backend fails closed");
    assert(first.textContent.includes("not available"),"Unavailable backend is explained");
    mode(null);
    let sent, resolvePending;
    window.EDExperimentalAdvancedBackend = {
        async capabilities(kind) {
            if (kind!=="text") throw Error("Wrong modality");
            return {available:true,models:[{id:"test-model",label:"Test LLM",parameters:[
                {id:"temperature",label:"Temperature",type:"number",min:0,max:2,default:.7},
            ]}]};
        },
        async text(args) {
            sent=args;
            if (args.text==="New revision") return new Promise(resolve=>{resolvePending=resolve;});
            return {text:args.text+"."};
        },
    };
    mode("text-inferencing");
    get("experimental-text-optimization-toggle").click();
    const model=await wait(()=>{const select=get("experimental-text-llm-model");return !select.disabled && select;});
    assert(!model.closest("section").hidden && !get("experimental-text-tome_ratio").closest("section").hidden,
        "Text gear adds LLM settings without replacing ToMe/NGMS");
    assert(!model.value && submit.disabled,"No model is picked silently");
    change(model,"test-model","change");
    const temperature=get("ed-text-llm-param-0");
    change(temperature,"4");
    assert(submit.disabled,"Invalid model parameter blocks the request");
    change(temperature,"0.9");
    assert(!submit.disabled,"Instruction and valid model configuration enable Submit");
    submit.click();
    await wait(()=>api.getInput(firstId).text==="Manual.");
    assert(sent.text==="Manual" && sent.instruction==="Improve punctuation." && sent.model==="test-model" &&
        sent.parameters.temperature===.9 && api.getInput(secondId).text==="Second entry",
        "Backend receives selected configuration; edited result keeps its stable entry ID only");
    btn(first,"Undo text edit").click();
    assert(api.getInput(firstId).text==="Manual","Undo reverses inference");
    btn(first,"Undo text edit").click();
    assert(api.getInput(firstId).text==="Original","Undo reverses an earlier manual edit");
    btn(first,"Redo text edit").click();
    btn(first,"Redo text edit").click();
    assert(api.getInput(firstId).text==="Manual.","Redo reapplies manual and inference changes");
    mode("image-editing");
    assert(!btn(first,"Submit edit instruction") && model.closest("section").hidden,
        "Leaving mode hides LLM config and instructions without destroying drafts");
    mode("text-inferencing");
    await wait(()=>!model.disabled && model.value==="test-model");
    assert(get("ed-text-llm-param-0").value==="0.9" && firstInstruction.value==="Improve punctuation.",
        "Re-entering the mode restores settings and the separate instruction draft");
    change(firstInput,"New revision");
    submit.click();
    await wait(()=>resolvePending);
    change(firstInput,"A more recent manual edit");
    resolvePending({text:"Stale result"});
    await new Promise(resolve=>setTimeout(resolve,50));
    assert(sent.signal.aborted && api.getInput(firstId).text==="A more recent manual edit",
        "A delayed result cannot overwrite a later manual revision");
    change(firstInstruction,"");
    assert(submit.hidden && submit.disabled,"Clearing instruction hides Submit again");
    change(firstInstruction,"Keep this with the entry.");
    btn(first,"Move entry down").click();
    assert(panel.querySelector("li:last-child").dataset.entryId===firstId &&
        get("ed-text-instruction-"+firstId).value==="Keep this with the entry.",
        "Reordering keeps the instruction and original reference");
    btn(first,"Undo text edit").click();
    assert(api.getInput(firstId).text==="New revision" && api.getInput(secondId).text==="Second entry",
        "Reordering keeps independent undo history");
    for (const name of ["negative","neutral","edit"]) {
        const drawer=api.open(name);
        drawer.querySelector("button[aria-label^=Add]").click();
        const row=drawer.querySelector("li"), id=row.dataset.entryId, input=row.querySelector("textarea");
        change(input,name); change(input,name+" draft");
        btn(row,"Undo text edit").click();
        btn(row,"Show or hide edit instruction").click();
        change(get("ed-text-instruction-"+id),"Polish this.");
        assert(api.getInput(id).text===name && !btn(row,"Submit edit instruction").disabled,
            name+" uses the same per-entry instruction and revision architecture");
    }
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
