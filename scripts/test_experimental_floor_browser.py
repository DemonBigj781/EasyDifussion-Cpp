#!/usr/bin/env python3
"""Real Firefox canvas, scroll and dialog checks using the app's Part 2 markup."""
import argparse
import test_experimental_sidebar_browser as fixture

fixture.SCRIPTS = ("navigation-sidebar","experimental-floor-core","latest-generation")
fixture.JS = r"""
(async () => {
 const $ = id => document.getElementById(id), checks = []
 const assert = (value,label) => { if (!value) throw Error(label); checks.push(label) }
 async function until(fn,label) {
   for(let i=0;i<280;i++) { const value=fn(); if(value) return value; await new Promise(r=>setTimeout(r,25)) }
   throw Error("Timed out: "+label)
 }
 const pref=$("experimental-sidebar-setting"), nav=$("experimental-left-sidebar")
 const floor=$("latest-generation-history"), editor=$("latest-generation-focus")
 const surface=$("latest-focus-media"), canvas=$("latest-focus-layer"), ref=$("experimental-floor-reference")
 const restore=$("latest-generation-restore"), toolbar=$("latest-focus-toolbar"), modes=[...toolbar.querySelectorAll("[data-p2-edit-mode]")]
 // Load precisely the original tool definitions; avoid starting the legacy popup.
 const legacySource=await (await fetch("/media/js/image-editor.js")).text()
 const legacy=document.createElement("script")
 legacy.textContent=legacySource.slice(0,legacySource.indexOf("const IMAGE_EDITOR_ACTIONS"))
 document.head.append(legacy)
 let legacyMoves=0
 const originalDraw=IMAGE_EDITOR_TOOLS.find(item=>item.id==="draw")
 const legacyMove=originalDraw.move
 originalDraw.move=(...args)=>{legacyMoves++;return legacyMove(...args)}
 const image=document.createElement("canvas")
 image.width=image.height=16
 const sourceCtx=image.getContext("2d")
 sourceCtx.fillStyle="rgb(255 0 0 / 40%)"; sourceCtx.fillRect(8,8,8,8)
 const original=image.toDataURL()
 function generated(output) { document.dispatchEvent(new CustomEvent("on_render_task_success",{detail:{stepUpdate:{status:"succeeded",output}}})) }
 function pointer(target,type,x,y,pointerType="mouse") {
   target.dispatchEvent(new PointerEvent(type,{bubbles:true,pointerType,isPrimary:true,pointerId:1,button:0,clientX:x,clientY:y}))
 }
 function mark(x=.25,y=.25) {
   const r=canvas.getBoundingClientRect(), point=[r.left+r.width*x,r.top+r.height*y]
   pointer(canvas,"pointerdown",...point)
   pointer(canvas,"pointermove",point[0]+1,point[1]+1)
   pointer(canvas,"pointerup",point[0]+1,point[1]+1)
 }
 function key(value) { floor.dispatchEvent(new KeyboardEvent("keydown",{key:value,bubbles:true})) }
 function double(target) { target.dispatchEvent(new MouseEvent("dblclick",{bubbles:true,cancelable:true})) }
 async function pixels(blob,x,y) {
   const b=await createImageBitmap(blob), p=document.createElement("canvas")
   p.width=b.width; p.height=b.height;const c=p.getContext("2d"); c.drawImage(b,0,0); b.close()
   return [...c.getImageData(x,y,1,1).data]
 }
 assert(nav.hidden && floor.hidden,"legacy UI stays default; floor hidden")
 pref.click()
 assert(!nav.hidden && !$("latest-generation-empty").hidden && $("latest-generation-empty").textContent.includes("Generated images"),"instructional empty floor")
 for(let i=0;i<33;i++) generated([{data:original}])
 await until(()=>window.EDSessionImages.list().length===33,"33 generations")
 const first=window.EDSessionImages.list()[0].id, earliest=window.EDSessionImages.list().at(-1).id
 assert(window.EDSessionImages.current().id===first && floor.querySelectorAll("article").length<=5,"latest default and virtual floor")
 key("End")
 await until(()=>window.EDSessionImages.current()?.id===earliest,"oldest generation")
 assert(window.EDSessionImages.current().id===earliest,"history reaches the earliest beyond old 24-item limit")
 key("Home")
 await until(()=>window.EDSessionImages.current()?.id===first,"most recent generation")
 floor.scrollTop=floor.clientHeight
 await until(()=>window.EDSessionImages.current()?.id===window.EDSessionImages.list()[1].id,"continuous scrolling to second")
 key("Home")
 const tile=await until(()=>[...floor.querySelectorAll("img")].find(img=>img.complete&&img.naturalWidth)?.parentElement,"image decoded")
 double(tile)
 await until(()=>editor.open,"image opens editor")
 assert(editor.open && !toolbar.hidden && !restore.hidden && modes.map(n=>n.textContent).join("/") === "View/Draw/Inpaint/Advanced Inpaint","edit mode and ordered bottom rail")
 assert(Number(getComputedStyle(restore).opacity)===.5,"back control opacity")
 modes[0].click()
 assert(toolbar.hidden && restore.hidden && editor.dataset.part2View==="true","fullscreen View hides controls")
 const r=surface.getBoundingClientRect()
 pointer(surface,"pointerdown",r.x+20,r.y+20,"touch"); pointer(surface,"pointerup",r.x+20,r.y+20,"touch")
 pointer(surface,"pointerdown",r.x+20,r.y+20,"touch"); pointer(surface,"pointerup",r.x+20,r.y+20,"touch")
 assert(!toolbar.hidden && !restore.hidden,"double-tap exits fullscreen View")
 modes[1].click()
 assert(getComputedStyle(ref).filter==="brightness(0.5)" && getComputedStyle(ref).opacity==="0.5" && getComputedStyle(surface).backgroundImage.includes("conic-gradient"),"Draw reference uses CSS-only dimming, alpha and checkerboard")
 $("latest-focus-color").value="#00ff00"; mark()
 assert(legacyMoves===1,"the experimental brush uses the original Easy Diffusion Draw primitive")
 double(canvas)
 assert(editor.dataset.part2Layer==="true","double-clicking drawing surface does not exit Draw")
 double(restore)
 assert(editor.open && canvas.hidden,"double-click back leaves Draw for Edit")
 let layers=await window.EDExperimentalEditor.composition(first)
 assert((await pixels(layers.original,4,4))[3]===0 && (await pixels(layers.image,4,4))[1]===255 &&
   (await pixels(layers.image,12,12))[3]===102,"original preserved and only Draw overlays generation composite; source alpha unchanged")
 modes[2].click()
 assert(ref.getContext("2d").getImageData(4,4,1,1).data[1]===255,"Inpaint reference includes Draw")
 mark(.2,.75)
 modes[3].click()
 $("latest-focus-color").value="#0000ff"; mark(.75,.2)
 layers=await window.EDExperimentalEditor.composition(first)
 assert(layers.mask && layers.maskOverlay && layers.advanced && (await pixels(layers.maskOverlay,3,12))[0]===255 &&
        (await pixels(layers.advanced,12,3))[2]===255 && (await pixels(layers.image,12,3))[3]===0,"standard mask and colored overlay are separate from image")
 double(restore); double(restore)
 await until(()=>!editor.open,"editor closes")
 generated([{data:"data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7",is_animated_gif:true}])
 await until(()=>window.EDSessionImages.current()?.kind==="animation","GIF floor output")
 generated([{data:original,is_video_frame:true,frame_index:1,fps:8},{data:original,is_video_frame:true,frame_index:0,fps:8}])
 await until(()=>window.EDSessionImages.current()?.kind==="frames" && floor.querySelector(".experimental-floor-play"),"backend frame stream playback")
 assert(window.EDSessionImages.current().kind==="frames","GIF and generated frame sequences are playable floor outputs")
 const blob=await (await fetch(original)).blob()
 await window.EDExperimentalEditor.setMask("known-source",blob,blob)
 assert(window.EDExperimentalEditor.hasLayer("known-source","mask") &&
   !window.EDExperimentalEditor.hasLayer("known-source","advanced") &&
   window.EDExperimentalEditor.listSources().some(x=>x.id==="known-source"),"Generate can discover only completed editor derivatives by asset ID")
 assert((await window.EDExperimentalEditor.composition("known-source")).mask instanceof Blob,"independent mask transfer registers an explicit source")
 document.dispatchEvent(new CustomEvent("ed:experimental-owner-changed",{detail:{owner:"other"}}))
 assert(window.EDSessionImages.list().length===0 && (await window.EDExperimentalEditor.composition(first))===null,"owner transition invalidates old history and image references")
 let activeOwner="other"
 window.EDExperimentalStorage={owner:async()=>activeOwner}
 const task={}
 document.dispatchEvent(new CustomEvent("before_task_start",{detail:{task}}))
 function transition(owner) {
   activeOwner=owner
   document.dispatchEvent(new CustomEvent("ed:experimental-owner-changed",{detail:{owner}}))
 }
 transition("next")
 document.dispatchEvent(new CustomEvent("on_render_task_success",{detail:{task,stepUpdate:{status:"succeeded",output:[{data:original}]}}}))
 await new Promise(r=>setTimeout(r,100))
 assert(window.EDSessionImages.list().length===0,"completion from a prior owner is discarded")
 generated([{data:original}])
 const latest=await until(()=>window.EDSessionImages.current()?.id,"next owner's image")
 async function diskCount() {
   return new Promise((resolve,reject)=> {
     const req=indexedDB.open("ed-experimental-floor-v1",1)
     req.onerror=()=>reject(req.error)
     req.onsuccess=()=> {
       const db=req.result, tx=db.transaction("blobs")
       const bin=tx.objectStore("blobs").getAll()
       tx.oncomplete=()=>{db.close();resolve(bin.result)}
       tx.onerror=()=>{db.close();reject(tx.error)}
     }
   })
 }
 assert((await window.EDSessionImages.getSource(latest)) instanceof Blob && (await diskCount()).length===1,
        "authenticated media roundtrips through the current workspace cache")
 const [encrypted] = await diskCount()
 assert(encrypted.version===1 && encrypted.iv.length===12 && encrypted.bytes instanceof ArrayBuffer &&
        Object.keys(encrypted).sort().join(",")==="bytes,iv,type,version" &&
        ![...new Uint8Array(encrypted.bytes).slice(0,8)].every((byte,i)=>byte===[137,80,78,71,13,10,26,10][i]),
        "browser disk data is ciphertext with no stored decryption key")
 transition(null)
 for(let i=0;i<80 && (await diskCount()).length;i++) await new Promise(r=>setTimeout(r,25))
 assert((await diskCount()).length===0 && !(await window.EDSessionImages.getSource(latest)),"owner transition cleans the transient cache")
 return {checks}
})().then(result => fetch("/result",{method:"POST",body:JSON.stringify(result)}),
          error => fetch("/result",{method:"POST",body:JSON.stringify({error:String(error),stack:error.stack})}));
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--firefox", default="firefox")
    parser.add_argument("--width", default=1280, type=int)
    args = parser.parse_args()
    for check in fixture.run(args.firefox,args.width):
        print("PASS",check)
