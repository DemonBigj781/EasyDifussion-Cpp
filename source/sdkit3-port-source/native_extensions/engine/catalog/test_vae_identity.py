from vae_identity import classify
def header(n,meta=None):
    return {"decoder.conv_in.weight":{"shape":[512,n,3,3]},"encoder.conv_out.weight":{"shape":[2*n,512,3,3]},"__metadata__":meta or {}}
assert classify(header(4))["family"] is None
assert classify(header(16))["family"] is None
assert classify(header(4),{"scaling_factor":.13025})["family"]=="xl"
assert classify(header(4),{"scaling_factor":.18215})["family"]=="v1"
assert classify(header(16),{"scaling_factor":.3611,"shift_factor":.1159})["family"]=="fx"
assert classify(header(16),{"scaling_factor":1.5305,"shift_factor":.0609})["family"]=="v3"
assert classify(header(4,{"latent_family":"fx"}))["family"] is None
assert classify(header(4,{"latent_family":"v1"}),{"scaling_factor":.13025})["family"] is None
assert classify({})["family"] is None
print("9 VAE identification checks passed")
