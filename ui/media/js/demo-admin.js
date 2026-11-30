window.DemoAdmin = (() => {
    async function init() {
        const status = await fetch("/auth/status",{cache:"no-store"}).then(r=>r.ok?r.json():{}).catch(()=>({}))
        if (!status.demo || status.authenticated || status.access_level !== -1) return
        const panel = document.createElement("div")
        panel.className = "panel-box"
        panel.innerHTML = `<h2>Administration — Demo</h2><p>Simulated settings and fictional hardware. Changes here never affect the server or generation.</p>
        <h3>Server settings</h3><label>Network sharing <input type="checkbox" checked></label>
        <label>Port <input type="number" value="10000" min="1" max="65535"></label>
        <label>Model directory <input value="/demo/models" readonly></label>
        <h3>Device Manager</h3><label>Model category <select id="demo-category"><option>Image</option><option>Image Edit</option><option>Animation</option><option>Animation Edit — Unused</option><option>Video</option><option>Video Edit</option></select></label>
        <label>Model type <select id="demo-type"><option>All model types</option><option>SDXL</option><option>Flux</option></select></label>
        <label>Model <select id="demo-model"><option>All models</option><option>Example checkpoint</option></select></label>
        <div id="demo-devices"></div><h3>Example accounts</h3><p>Demo Developer — Level 1<br>Demo User — Level 0</p>
        <button type="button" id="demo-save">Save simulated settings</button>
        <button type="button" id="demo-reset">Simulate server restart</button>
        <button type="button" id="demo-enums">Simulate enum refresh</button>
        <p role="status" id="demo-result"></p>`
        const modules = ["KSampler","Text encoder","VAE encoding","VAE decoding","ControlNet"]
        const state = new Map()
        const key = () => ["category","type","model"].map(x=>panel.querySelector("#demo-"+x).value).join("|")
        const grid = panel.querySelector("#demo-devices")
        function render() {
            grid.replaceChildren()
            for (const module of modules) {
                const label = document.createElement("label"); label.textContent = module+" "
                const select = document.createElement("select")
                for (const d of ["Inherit default","Automatic","Demo CPU","Demo GPU 0","Demo GPU 1"]) select.add(new Option(d,d))
                select.value = state.get(key()+"|"+module)||"Inherit default"
                select.onchange = () => state.set(key()+"|"+module,select.value)
                label.append(select);grid.append(label,document.createElement("br"))
            }
        }
        for(const x of ["category","type","model"]) panel.querySelector("#demo-"+x).onchange=render
        render()
        for(const [id,message] of [["save","Simulated settings saved for this page."],["reset","Simulated restart complete."],["enums","Simulated catalog refreshed."]]) panel.querySelector("#demo-"+id).onclick=()=>{panel.querySelector("#demo-result").textContent=message}
        createTab({id:"demo-admin",label:"Administration (Demo)",icon:"shield",content:panel})
        const account = document.getElementById("account-status")
        if(account) account.textContent="Demo session — anonymous"
    }
    return {init}
})()
