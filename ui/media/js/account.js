;(function () {
    const status = document.getElementById("account-status")
    const logout = document.getElementById("account-logout")
    const error = document.getElementById("account-error")
    if (!status || !logout) return
    const saveRows = ["save_to_disk", "diskPath", "metadata_output_format"]
    // Fail closed while persistent gallery storage is unavailable.
    for (const id of saveRows) {
        const row = document.querySelector('[data-setting-id="' + id + '"]')
        if (row) row.style.display = "none"
    }
    const save = document.getElementById("save_to_disk")
    if (save) { save.checked = false; save.disabled = true }
    fetch("/auth/status", {cache:"no-store", credentials:"same-origin"})
        .then(r => { if (!r.ok) throw Error("Session unavailable"); return r.json() })
        .then(s => { status.textContent = s.authenticated ? "Signed in" : s.anonymous ? "Anonymous session" : "Not signed in" })
        .catch(() => { status.textContent = "Session status unavailable" })
    logout.addEventListener("click", async () => {
        logout.disabled = true
        document.dispatchEvent(new Event("ed:account-signout-start"))
        try {
            const r = await fetch("/auth/logout", {method:"POST", credentials:"same-origin"})
            if (!r.ok) throw Error("Logout failed")
            document.dispatchEvent(new Event("ed:account-signout-complete"))
            location.replace("/")
        } catch (e) {
            error.textContent = e.message
            logout.disabled = false
            document.dispatchEvent(new Event("ed:account-signout-failed"))
        }
    })
})()
