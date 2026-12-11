#!/usr/bin/env python3
"""Use the real drawer UI, reference store, workflow selector and synthetic capabilities."""
import argparse
import test_experimental_sidebar_browser as harness

harness.SCRIPTS = (
    "experimental-text-entries", "navigation-sidebar", "experimental-floor-core",
    "latest-generation","text-processing", "workflow-mode", "experimental-generate-references",
    "experimental-generate-panel",
)
harness.JS = r"""
(async ()=>{
 const $=id=>document.getElementById(id),checks=[];
 const check=(ok,name)=>{if(!ok) throw Error(name);checks.push(name)};
 const until=async(fn,name)=>{
    for(let i=0;i<130;i++){const result=fn(); if(result)return result;await new Promise(r=>setTimeout(r,20))}
    throw Error("Timed out: "+name);
 };
 const positive={id:"positive",label:"Positive Prompt",kind:"text",role:"positive",required:true};
 const control={id:"controlnet",label:"ControlNet",kind:"controlnet"};
 const width=(max=1024)=>({id:"width",section:"Dimensions",label:"Width",type:"number",min:8,max,step:8,default:512});
 const cfg={id:"cfg",label:"CFG",section:"Sampling",type:"number",min:1,max:20,step:1,default:7};
 const vae={id:"vae",label:"Companion VAE",section:"Model",type:"select",default:"vae",options:[{value:"vae",label:"VAE"}]};
 const frames=(section)=>({id:"frames",section,label:"Frames",type:"integer",min:2,max:32,step:1,default:16});
 const records={
   image:[
      {id:"img-a",label:"Image A",slots:[positive,control],fields:[width(),cfg]},
      {id:"img-b",label:"Image B",slots:[positive,control],fields:[{...width(),default:256}]},
      {id:"img-c",label:"Image C",slots:[positive],fields:[width(512)]},
      {id:"wrong",label:"Wrong Mode",modes:["text"],slots:[],fields:[]},
      {id:"double",label:"Double control",slots:[positive,control,{...control,id:"second"}],fields:[]},
   ],
   video:[{id:"vid",label:"Video",slots:[positive],fields:[width(),vae,frames("Temporal Parameters")]}],
   animation:[{id:"anim",label:"Animation",slots:[positive],fields:[{...width(),section:"Sequence Parameters"},frames("Sequence Parameters")]}],
   text:[],
 };
 let submits=[];
 window.EDExperimentalGenerateBackend={
   catalog:async mode=>records[mode],
   optimizationCapabilities:(mode,model,settings)=>({
     tome_ratio:{available:mode==="image" && model?.id==="img-a",min:0,max:.5,step:.01},
     negative_guidance_min_sigma:{available:mode==="image" && model?.id==="img-a" && settings.cfg>1,min:0},
   }),
   submit:async request=>{submits.push(request); return {status:"succeeded"}}
 };
 let activeControl={id:"c-1",name:"Control A",preprocessor:"canny",args:{low:.1},blob:new Blob([])};
 window.EDExperimentalImage={getInput:()=>({id:"image-a",name:"Source",controlNet:activeControl})};
 const preference=$("experimental-sidebar-setting");
 preference.click();
 const target=$("tab-experimental-generate");
 const holder=$("experimental-generate-drawer");
 const panel=()=>holder.querySelector("form");
 const model=()=>holder.querySelector("[data-generate-model]");
 const param=id=>holder.querySelector('[data-generate-parameter="'+id+'"]');
 const ref=id=>holder.querySelector('[data-generate-reference="'+id+'"]');
 const submit=()=>holder.querySelector("[data-generate-submit]");
 const section=name=>holder.querySelector('[data-generate-section="'+name+'"]');
 const toggle=async(name,open)=>{
   const box=section(name), handle=box?.querySelector("summary");
   if (!handle) throw Error(name+" has no expandable header");
   if (box.open!==open) {
      const turned=new Promise(resolve=>box.addEventListener("toggle",resolve,{once:true}));
      handle.scrollIntoView({block:"center"});
      const rect=handle.getBoundingClientRect();
      if (!handle.contains(document.elementFromPoint(rect.left+rect.width/2,rect.top+rect.height/2)))
        throw Error(name+" header is not reachable");
      handle.click();
      await turned;
   }
   if (box.open!==open) throw Error(name+" did not change its expansion state");
 };
 const expectSections=names=>[...holder.querySelectorAll("[data-generate-section]")].map(x=>x.dataset.generateSection).join("|")===names.join("|");
 const set=(where,value,event="change")=>{
    where.value=value;where.dispatchEvent(new Event(event,{bubbles:true}));
 };
 function textInput(value){
   const drawer=window.EDTextProcessing.open("positive");
   drawer.querySelector("button[aria-label^='Add']").click();
   const entry=[...drawer.querySelectorAll("textarea")].at(-1);
   set(entry,value,"input");
   return entry.closest("li");
 }
 const first=textInput("Do not choose automatically"), second=textInput("Explicit prompt");
 const id=second.dataset.entryId;
 const switchMode=async(mode,name)=>{
    // Pass through the actual installed desired-output selector, then reopen Generate.
    $("experimental-workflow-mode").click();
    const entry=await until(()=>!$("experimental-workflow-menu").hidden&&
        $("experimental-workflow-menu").querySelector('[data-mode="'+mode+'"]'),"output option");
    entry.click();
    target.click();
    await until(()=>panel()?.getAttribute("aria-label")===name+" generation" &&
         !model().firstElementChild.textContent.includes("Checking"),name+" catalog");
 };
 target.click();
 await until(()=>model()?.options.length===4,"valid image catalog only");
 check(![...model().options].some(x=>["wrong","double"].includes(x.value)),"incompatible and two-ControlNet models filtered");
 check(expectSections(["Model","Input References","Dimensions","Sampling","Parameters","Output"]),"Image section order");
 check(submit().disabled,"no selected model cannot generate");
 set(model(),"img-a");
 check(submit().disabled&&param("cfg"),"Image A model capability and required input");
 const tome=$("experimental-text-tome_ratio"), ngms=$("experimental-text-negative_guidance_min_sigma");
 check(!tome.disabled&&!ngms.disabled,"selected model capabilities reach Text optimization controls");
 set(tome,"0.2","input");set(ngms,"12.5","input");
 set(param("cfg"),"1","input");
 check(ngms.disabled&&ngms.value==="12.5"&&window.EDTextProcessing.getOptimizations().negative_guidance_min_sigma===0,
   "unsupported guidance temporarily disables NGMS without discarding its setting");
 set(param("cfg"),"7","input");
 check(!ngms.disabled&&window.EDTextProcessing.getOptimizations().negative_guidance_min_sigma===12.5,
   "restoring standard guidance restores the effective setting");
 set(param("width"),"640","input");
 set(ref("positive"),id);
 set(ref("controlnet"),"c-1");
 check(!submit().disabled&&holder.textContent.includes("Originating preprocessor: canny"),"one control reference and metadata exposed");
 for (const name of ["Model","Input References","Dimensions","Sampling","Parameters","Output"]) {
   await toggle(name,false);
   await toggle(name,true);
 }
 check(param("width").value==="640"&&ref("positive").value===id,"every image section toggles without losing current selections");
 await toggle("Dimensions",false);
 check(param("width").getClientRects().length===0,"collapsed settings are not visible");
 await toggle("Output",false);
 check(submit().getClientRects().length>0&&!submit().disabled,"Generate remains available when Output is contracted");
 await toggle("Output",true);
 await toggle("Dimensions",true);
 if (innerWidth <= 540) {
   const shelf=$("tab-content-experimental-generate");
   const tapTargetVisible=()=>{
     const rect=submit().getBoundingClientRect();
     const x=rect.left+rect.width/2, y=rect.top+rect.height/2;
     return rect.width>0 && rect.height>=44 && rect.top>=0 && rect.bottom<=innerHeight &&
       submit().contains(document.elementFromPoint(x,y));
   };
   shelf.scrollTop=0;
   check(shelf.scrollHeight>shelf.clientHeight,"mobile drawer has scrollable configuration");
   check(tapTargetVisible(),"Generate is tappable at the top of a long mobile drawer");
   shelf.scrollTop=shelf.scrollHeight;
   check(tapTargetVisible(),"Generate stays tappable after scrolling the mobile drawer");
   shelf.scrollTop=0;
 }
 second.querySelector("[aria-label='Move entry up']")?.click();
 check(ref("positive").value===id,"reordered text keeps reference identity");
 await toggle("Dimensions",false);
 set(model(),"img-b");
 check(!section("Dimensions").open,"model re-render preserves collapsed sections");
 check(param("width").value==="640"&&!param("cfg"),"switch carries only compatible model settings");
 await toggle("Dimensions",true);
 set(param("width"),"768","input");
 set(model(),"img-c");
 check(param("width").value==="512"&&!ref("controlnet"),"out-of-range prior value and unsupported reference not applied");
 set(model(),"img-a");
 check(param("width").value==="640"&&ref("controlnet").value==="c-1","return restores model-specific setting and prior reference");
 await toggle("Sampling",false);
 await switchMode("video","Video");
 check(expectSections(["Model","Input References","Dimensions","Temporal Parameters","Sampling","Output"]),"Video section order");
 set(model(),"vid");
 check(tome.disabled&&ngms.disabled&&window.EDTextProcessing.getOptimizations().tome_ratio===0,
   "Video suppresses retained text optimizations");
 check(param("frames")&&param("vae"),"Video temporal and companion model controls");
 await switchMode("animation","Animation");
 check(expectSections(["Model","Input References","Sequence Parameters","Sampling","Output"]),"Animation section order");
 set(model(),"anim");
 check(param("frames")&&!param("vae"),"Animation sequence settings, not Video options");
 await switchMode("text","Text");
 check(expectSections(["Model","Input References","Generation Parameters","Output"])&&submit().disabled,"Text layout honest without a supported backend");
 await switchMode("image","Image");
 check(model().value==="img-a"&&param("width").value==="640"&&ref("positive").value===id,"mode switch preserves references and selected config");
 check(!section("Sampling").open,"returning to a mode restores its section state");
 set(param("width"),"641","input");
 check(submit().disabled&&holder.textContent.includes("Invalid setting"),"unsupported dimension rejected before transport");
 set(param("width"),"640","input");
 submit().click();
 await until(()=>submits.length===1,"submission");
 check(submits[0].model==="img-a"&&submits[0].references.find(x=>x.slot==="positive").input.text==="Explicit prompt"&&
   submits[0].references.find(x=>x.slot==="controlnet").input.args.low===.1,"submit materializes selected stable text and ControlNet metadata only");
 check(submits[0].optimizations.tome_ratio===0.2&&submits[0].optimizations.negative_guidance_min_sigma===12.5,
   "Generate submits the effective optimization snapshot only for a compatible model");
 activeControl={...activeControl,id:"c-2",name:"New control"};
 document.dispatchEvent(new Event("ed:experimental-image-changed"));
 check(ref("controlnet").value==="!missing"&&submit().disabled,"new ControlNet does not silently redirect old reference");
 set(ref("controlnet"),"");
 second.querySelector("button[aria-label='Delete entry']").click();
 check(ref("positive").value==="!missing"&&submit().disabled,"deleted prompt leaves visible missing reference and blocks submission");
 check(first.isConnected,"deletion does not damage unrelated text");
 return {checks};
})().then(result=>fetch("/result",{method:"POST",body:JSON.stringify(result)}),
          error=>fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""

if __name__ == "__main__":
    options=argparse.ArgumentParser()
    options.add_argument("--width",type=int,default=1280)
    args=options.parse_args()
    for name in harness.run("firefox",args.width):
        print("PASS",name)
