from providers import resolve
sd={"provider":"stable-diffusion","verified":True}
kit={"provider":"sdkit3","verified":True}
assert resolve("diffusion",[kit,sd])==sd
assert resolve("diffusion",[kit])==kit
assert resolve("diffusion",[dict(sd,verified=False),kit])==kit
assert resolve("language",[{"provider":"llama","verified":True}])["provider"]=="llama"
for domain,candidates in [("diffusion",[sd,sd]),("compute",[kit]),("unknown",[]),("diffusion",[dict(sd,verified=False)])]:
    try: resolve(domain,candidates); assert False
    except ValueError: pass
print("8 provider selection checks passed")
