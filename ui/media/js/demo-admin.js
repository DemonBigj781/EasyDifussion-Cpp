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
        <div class="device-manager-advanced-setting">
            <label><input type="checkbox" role="switch" id="demo-advanced-configuration" aria-describedby="demo-advanced-hint"> Advanced Configuration</label>
            <small id="demo-advanced-hint">Off: choose one device for loading and processing. On: choose them separately.</small>
        </div>
        <section class="device-manager-panel" aria-labelledby="demo-device-manager-title">
        <h3 id="demo-device-manager-title">Device Manager</h3>
        <div class="device-manager-grid device-manager-filters" role="group" aria-label="Model filters">
        <label class="device-manager-card"><span>Model category</span><select id="demo-category"><option>Image</option><option>Image Edit</option><option>Animation</option><option>Animation Edit — Unused</option><option>Video</option><option>Video Edit</option></select></label>
        <label class="device-manager-card"><span>Model type</span><select id="demo-type"><option>All model types</option><option>SDXL</option><option>Flux</option></select></label>
        <label class="device-manager-card"><span>Model</span><select id="demo-model"><option>All models</option><option>Example checkpoint</option></select></label>
        </div><div class="device-manager-assignments-divider device-manager-assignment-grid">
        <div class="device-manager-placement" id="demo-main-placement" hidden>
        <h4 class="device-manager-table-title">Main Loader</h4>
        <p class="device-manager-section-note">Where weights are held after loading, not where they run. These choices are simulated.</p>
        <table class="device-manager-table" aria-label="Main Loader">
        <thead><tr><th scope="col">Weights</th><th scope="col">Load into</th></tr></thead>
        <tbody id="demo-main-loader"></tbody></table></div>
        <div class="device-manager-processing"><h4 class="device-manager-table-title">Main processing</h4>
        <table class="device-manager-table" aria-label="Main processing">
        <thead><tr><th scope="col">Module</th><th scope="col">Run on</th></tr></thead>
        <tbody id="demo-main-compute"></tbody></table></div>
        <div class="device-manager-placement" id="demo-vae-placement" hidden>
        <h4 class="device-manager-table-title">VAE loading</h4>
        <table class="device-manager-table" aria-label="VAE loading">
        <thead><tr><th scope="col">VAE role</th><th scope="col">Load into</th></tr></thead>
        <tbody id="demo-vae-loader"></tbody></table></div>
        <div class="device-manager-processing"><h4 class="device-manager-table-title">VAE processing</h4>
        <table class="device-manager-table" aria-label="VAE processing">
        <thead><tr><th scope="col">Module</th><th scope="col">Run on</th></tr></thead>
        <tbody id="demo-vae-devices"></tbody></table></div>
        <div class="device-manager-other"><h4 class="device-manager-table-title">Latent interposer models</h4>
        <table class="device-manager-table" aria-label="Latent interposer models">
        <thead><tr><th scope="col">Model</th><th scope="col">Run on</th></tr></thead>
        <tbody id="demo-latent-devices"></tbody></table>
        <p class="device-manager-section-note">Control VAE is the target VAE for a ControlV Interpose entry. It sets the latent format for following controls without changing the main encode or decode VAE. There is no separate device selector for it yet.</p>
        </div>
        <div class="device-manager-other"><h4 class="device-manager-table-title">Control processing</h4>
        <table class="device-manager-table" aria-label="Control processing">
        <thead><tr><th scope="col">Processor</th><th scope="col">Run on</th></tr></thead>
        <tbody id="demo-control-devices"></tbody></table></div>
        <div class="device-manager-other"><h4 class="device-manager-table-title">Other device assignments</h4>
        <table class="device-manager-table" aria-label="Other device assignments">
        <thead><tr><th scope="col">Module</th><th scope="col">Device</th></tr></thead>
        <tbody id="demo-devices"></tbody></table></div></div></section><h3>Example accounts</h3><p>Demo Developer — Level 1<br>Demo User — Level 0</p>
        <button type="button" id="demo-save">Save simulated settings</button>
        <button type="button" id="demo-reset">Simulate server restart</button>
        <button type="button" id="demo-enums">Simulate enum refresh</button>
        <p role="status" id="demo-result"></p>`
        const modules = [
            ["Checkpoint","Main model weights."],
            ["CLIP / text encoder","Bundled encoder or a separate file selected in Image Settings."],
            ["KSampler","Runs image denoising."],
            ["CLIP / text encoder","Runs text encoding."],
            ["Encode VAE","Holds the weights for encoding inputs."],
            ["Intermediary VAE","Holds the weights for a VAE used mid-chain."],
            ["Decode VAE","Holds the weights for decoding output."],
            ["Encode VAE","Converts inputs to latents."],
            ["Intermediary VAE","Runs a VAE at a step in the middle of the chain."],
            ["Decode VAE","Decodes the final output."],
            ["Encode latent interposer","Adapts latents before sampling."],
            ["Decode latent interposer","Adapts latents before decoding."],
            ["ControlNet","Applies structural guidance."],
            ["Uni-ControlNet","Unified conditioning for SD1.x."],
            ["ControlNet Union","Multiple control types in one SDXL model."],
            ["Lite","Runs ControlNet-LLLite."],
            ["IP-Adapter","Runs image-reference projection."],
            ["CLIP-Vision encoding","Encodes image references."],
        ]
        const state = new Map()
        const key = () => ["category","type","model"].map(x=>panel.querySelector("#demo-"+x).value).join("|")
        const mainLoader = panel.querySelector("#demo-main-loader")
        const mainCompute = panel.querySelector("#demo-main-compute")
        const vaeLoader = panel.querySelector("#demo-vae-loader")
        const vaeDevices = panel.querySelector("#demo-vae-devices")
        const latentDevices = panel.querySelector("#demo-latent-devices")
        const controlDevices = panel.querySelector("#demo-control-devices")
        const otherDevices = panel.querySelector("#demo-devices")
        const advanced = panel.querySelector("#demo-advanced-configuration")
        const modeHeadings = [mainCompute, vaeDevices].map(body => body.parentElement.tHead.rows[0].cells[1])
        const placements = ["main", "vae"].map(section => panel.querySelector("#demo-" + section + "-placement"))
        function renderMode() {
            placements[0].parentElement.classList.toggle("device-manager-split", advanced.checked)
            for (const section of placements) section.hidden = !advanced.checked
            for (const heading of modeHeadings) heading.textContent = advanced.checked ? "Run on" : "Load & run on"
            mainCompute.rows[0].querySelector("label").textContent = advanced.checked ? "KSampler" : "Checkpoint / KSampler"
        }
        advanced.addEventListener("change", renderMode)
        function render() {
            mainLoader.replaceChildren()
            mainCompute.replaceChildren()
            vaeLoader.replaceChildren()
            vaeDevices.replaceChildren()
            latentDevices.replaceChildren()
            controlDevices.replaceChildren()
            otherDevices.replaceChildren()
            for (const [index, [module, description]] of modules.entries()) {
                const row = document.createElement("tr")
                const name = document.createElement("th"); name.scope = "row"
                const choice = document.createElement("td")
                const label = document.createElement("label"); label.textContent = module
                const detail = document.createElement("small"); detail.textContent = description
                const select = document.createElement("select")
                select.id = "demo-device-" + index; label.htmlFor = select.id
                const choices = index < 2 || (index >= 4 && index < 7) ? ["Backend default","Demo CPU RAM","Demo GPU 0 memory","Demo GPU 1 memory"]
                    : ["Inherit default","Automatic","Demo CPU","Demo GPU 0","Demo GPU 1"]
                for (const d of choices) select.add(new Option(d,d))
                select.value = state.get(key()+"|"+index)||choices[0]
                select.onchange = () => state.set(key()+"|"+index,select.value)
                name.append(label,detail);choice.append(select);row.append(name,choice)
                ;(index < 2 ? mainLoader : index < 4 ? mainCompute : index < 7 ? vaeLoader : index < 10 ? vaeDevices : index < 12 ? latentDevices : index < 17 ? controlDevices : otherDevices).append(row)
            }
            renderMode()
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
