"""Download and prepare one model for the V100 engine.

    python prepare.py q3_k_xxs            (names: see models.json or the README)
    python prepare.py q3_k_xxs --data D:\\qwen4     (where the files go; default: the "data" folder next to this script)

It downloads the engine bundle from this repository's release (once), the model file, the n-gram table, the drafter and the
picture reader from Hugging Face, then converts the model file into the form the engine reads. Finished steps are skipped,
so it is safe to run again after a broken download."""
import argparse, hashlib, json, subprocess, sys, urllib.request, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "models.json").read_text(encoding="utf-8"))
BUNDLE_URL = "https://github.com/Abdelhayali/v100_qwen4_35/releases/latest/download/v100-qwen4-engine-win64.zip"


def run(*args):
    print(">", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def bundle():
    """The engine, the picture reader and the server: one zip from the release page, unpacked into ./bundle."""
    b = HERE / "bundle"
    if (b / "engine" / "strata.exe").is_file():
        return b
    z = HERE / "v100-qwen4-engine-win64.zip"
    if not z.is_file():
        print("downloading the engine bundle (about 0.6 GB) ...", flush=True)
        urllib.request.urlretrieve(BUNDLE_URL, z)
    with zipfile.ZipFile(z) as f:
        f.extractall(b)
    return b


def hf(repo, name, dest, revision=None):
    if (dest / name).is_file():   # already here
        return dest / name
    from huggingface_hub import hf_hub_download
    dest.mkdir(parents=True, exist_ok=True)
    print("downloading", name, "from", repo, flush=True)
    return Path(hf_hub_download(repo, name, revision=revision, local_dir=str(dest)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(CFG["models"]))
    ap.add_argument("--data", default=str(HERE / "data"))
    a = ap.parse_args()
    m = CFG["models"][a.model]
    data = Path(a.data)
    b = bundle()
    tools = b / "strata" / "tools"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(b / "strata" / "requirements.txt"), "huggingface_hub"], check=True)

    # 1. the model file (shard 1) and its two derived forms
    d = data / m["file"].split("-00001")[0]
    shard = d / m["file"]
    if not (shard.is_file() and shard.stat().st_size == m["bytes"]):
        shard = hf(CFG["repo"], m["file"], d, CFG["revision"])
    if m.get("sha256") and not (d / "sha256.ok").is_file():
        if sha256(shard) != m["sha256"]:
            sys.exit(f"{shard}: the SHA-256 does not match; delete the file and run again")
        (d / "sha256.ok").write_text(m["sha256"])
    trunk, pack = d / "trunk40.gguf", d / "pack"
    if not trunk.is_file():
        run(tools / "qwen4_split_gguf.py", "--gguf", shard, "--out", trunk)
    if not (pack / "native_experts.txt").is_file():
        run(tools / "iq_pack.py", "--gguf", trunk, "--out", pack, "--compat-bf16")

    # 2. the n-gram table (stays on the disk; the engine reads rows from it while it runs: put it on an SSD)
    hf(CFG["repo"], CFG["tables"][m["table"]], data / "tables", CFG["revision"])

    # 3. the drafter, packed to 4 bits
    dd = data / "drafter"
    out = dd / "qwen4-dflash2-q4_0.pack"
    if not out.is_file():
        for name in CFG["drafter"]["files"]:
            hf(CFG["drafter"]["repo"], name, dd)
        run(tools / "dflash2_pack.py", dd / "model.safetensors", dd / "config.json", out, "--q4_0", "--q4_0-selector")

    # 4. the picture reader (runs on the CPU)
    hf(CFG["picture_reader"]["repo"], CFG["picture_reader"]["file"], data / "pictures")
    print("\nREADY. Start it with:  python run.py", a.model, flush=True)


if __name__ == "__main__":
    main()
