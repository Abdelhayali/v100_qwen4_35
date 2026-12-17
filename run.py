"""Start one prepared model on the V100 as an OpenAI-compatible server.

    python run.py q3_k_xxs                 -> http://127.0.0.1:8080/v1
    python run.py q3_k_xxs --port 9000 --data D:\\qwen4 --gpu 1 --no-pictures

The text model runs on the V100 alone. The picture reader runs on the CPU, so it takes no memory from the card.
Stop it with Ctrl+C."""
import argparse, json, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "models.json").read_text(encoding="utf-8"))


def fwd(p):
    return str(p).replace("\\", "/")


def card(index):
    """The UUID of the card to use: --gpu N (nvidia-smi's number), else the first V100, else card 0."""
    rows = [l.split(", ") for l in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,uuid", "--format=csv,noheader"], text=True).splitlines()]
    if index is not None:
        return [r for r in rows if r[0] == str(index)][0]
    return ([r for r in rows if "V100" in r[1]] or rows)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=sorted(CFG["models"]))
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--no-pictures", action="store_true")
    a = ap.parse_args()
    m = CFG["models"][a.model]
    data, b = Path(a.data), HERE / "bundle"
    d = data / m["file"].split("-00001")[0]
    need = [b / "engine" / "strata.exe", d / "trunk40.gguf", d / "pack" / "native_experts.txt",
            data / "tables" / CFG["tables"][m["table"]], data / "drafter" / "qwen4-dflash2-q4_0.pack"]
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        sys.exit("not prepared yet (run: python prepare.py %s):\n  %s" % (a.model, "\n  ".join(missing)))

    args = ["--pack", fwd(d / "pack"), "--native", fwd(d / "trunk40.gguf"), "--native-dense-gguf", fwd(d / "trunk40.gguf"),
            "--ple-gguf", fwd(data / "tables" / CFG["tables"][m["table"]]), "--ple-io", "direct",
            "--kv", "int8", "--kv-resident", "16384", "--max-context", str(m["context"]), "--prefill", "4096",
            "--expert-cache", "10240", "--vram-reserve-mib", str(m["vram_reserve_mib"]),
            "--expert-profile", fwd(HERE / "expert-profile-40x256-uniform.bin"), "--prompt-cache", "4",
            "--conversation-cache-mib", "4096", "--conversation-cache-min-tokens", "1024",
            "--mtp-draft-vocab", fwd(b / "strata" / "data" / "draft_vocab_en.bin"), "--spec", "8", "--draft-conf", "0.35"]
    if m["deterministic"]:
        args.append("--deterministic")
    cfg = {"exe": fwd(b / "engine" / "strata.exe"), "args": args, "cwd": fwd(b / "strata"),
           "tokenizer": fwd(d / "pack" / "tokenizer"), "model_name": "qwen4-35b-a3b", "log": fwd(HERE / f"engine-{a.model}.log"),
           "gpu": 0, "cuda": 12, "arch": "qwen4exp", "undeclared_tool_calls": "call",
           "drafting": "dflash2", "dflash2": {"pack": fwd(data / "drafter" / "qwen4-dflash2-q4_0.pack"), "tap": "block-input"},
           "user_args": ["--draft-conf", "0.35", "--spec", "8"]}
    if m["env"]:
        cfg["env"] = m["env"]
    if not a.no_pictures:
        args.append("--vision")   # no "gpu" key in the vision section: the picture reader loads on the CPU
        cfg["vision"] = {"exe": fwd(b / "vision" / "strata-vision.exe"), "mmproj": fwd(data / "pictures" / CFG["picture_reader"]["file"]),
                         "model": fwd(d / "trunk40.gguf"), "max_tokens": 1024}
    path = HERE / f"config-{a.model}.json"
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")

    idx, name, uuid = card(a.gpu)
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=uuid, PYTHONIOENCODING="utf-8", PYTHONPATH=cfg["cwd"])
    print(f"{m['title']}\ncard {idx}: {name}\nserver: http://{a.host}:{a.port}/v1   (loading takes 2-3 minutes; engine log: {cfg['log']})", flush=True)
    try:
        subprocess.run([sys.executable, "-m", "serve.server", "--engine", "strata", "--config", str(path), "--port", str(a.port),
                        "--no-api-key", "--host", a.host], cwd=cfg["cwd"], env=env)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
