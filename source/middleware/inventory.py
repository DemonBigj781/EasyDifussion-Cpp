"""Compare GGML source trees without changing any provider."""
import hashlib,json,re,sys
from pathlib import Path
def inventory(root):
    root=Path(root)
    files={}
    for folder in ("include","src"):
        for p in sorted((root/folder).rglob("*")):
            if p.is_file() and p.suffix in (".h",".hpp",".c",".cpp",".cu",".cuh",".cmake",".metal"):
                files[str(p.relative_to(root))]=hashlib.sha256(p.read_bytes()).hexdigest()
    cmake=(root/"CMakeLists.txt").read_text()
    version=re.findall(r"set\(GGML_VERSION_(?:MAJOR|MINOR|PATCH)\s+([0-9]+)\)",cmake)
    return {"version":".".join(version) or "unknown","files":files}
def compare(base,other):
    a,b=base["files"],other["files"]
    return {"identical":sum(a[k]==b[k] for k in a.keys()&b.keys()),"changed":sorted(k for k in a.keys()&b.keys() if a[k]!=b[k]),"exclusive":sorted(b.keys()-a.keys()),"missing":sorted(a.keys()-b.keys())}
if __name__=="__main__":
    trees={name:inventory(path) for name,path in (arg.split("=",1) for arg in sys.argv[1:])}
    base=trees["upstream"]
    print(json.dumps({name:{"version":v["version"],"file_count":len(v["files"]),"comparison":compare(base,v)} for name,v in trees.items()},indent=2))
