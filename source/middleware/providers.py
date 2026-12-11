"""Explicit feature selection; file similarity is not proof of compatibility."""
PRIORITY={
 "diffusion":("stable-diffusion","sdkit3"),
 "language":("llama",),
 "compute":("ggml",),
 "application":("easydiffusion",),
}
def resolve(domain, candidates):
    if domain not in PRIORITY:
        raise ValueError("Unknown feature domain: "+domain)
    for provider in PRIORITY[domain]:
        matches=[c for c in candidates if c["provider"]==provider and c.get("verified") is True]
        if len(matches)>1:
            raise ValueError("Ambiguous implementation: "+provider)
        if matches:
            return matches[0]
    raise ValueError("No verified implementation for "+domain)
