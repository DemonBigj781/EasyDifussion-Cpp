;(async function(){
    const auth=await fetch("/auth/status",{cache:"no-store"}).then(r=>r.ok?r.json():{}).catch(()=>({}))
    if(!auth.authenticated||![1,2].includes(auth.user?.access_level))return
    const panel=document.createElement("div")
    panel.className="panel-box"
    panel.innerHTML='<h2>Testing</h2><p>Developer and administrator model diagnostics.</p><label>Model type <select><option>VAE</option></select></label><p><label>Model <select data-model></select></label> <button type="button" data-refresh>Refresh</button></p><button type="button" data-inspect>Inspect metadata and tensor topology</button><pre data-result role="status"></pre><p>Behavioral testing and live relocation are not yet available. Offline relocation requires the generation service to be stopped.</p>'
    const select=panel.querySelector("[data-model]"), result=panel.querySelector("[data-result]")
    let models=[]
    async function request(url,options){
        const r=await fetch(url,{cache:"no-store",...options})
        const data=await r.json()
        if(!r.ok)throw new Error(typeof data.detail==="string"?data.detail:"Request failed")
        return data
    }
    async function refresh(){
        try{
            models=(await request("/developer/vae/models")).models
            select.replaceChildren()
            models.forEach((m,i)=>select.add(new Option(m.path+" — "+(m.family||"Unclassified"),String(i))))
            result.textContent=models.length?"Select a model to inspect.":"No VAE files found."
        }catch(e){result.textContent=e.message}
    }
    panel.querySelector("[data-refresh]").onclick=refresh
    panel.querySelector("[data-inspect]").onclick=async()=>{
        const m=models[Number(select.value)]
        if(!m)return
        try{result.textContent=JSON.stringify(await request("/developer/vae/inspect",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({root:m.root,path:m.path})}),null,2)}
        catch(e){result.textContent=e.message}
    }
    createTab({id:"model-testing",label:"Testing",icon:"flask",content:panel})
    await refresh()
})()
