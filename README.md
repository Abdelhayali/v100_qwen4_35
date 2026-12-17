# Qwen4-35B-A3B on a single Tesla V100 16 GB: up to 295 tok/s

![About 300 tokens per second on a single Tesla V100 16 GB with Qwen4-35B-A3B](v100-300tps.png)

A ready engine, three models and two scripts. One V100, 1M-token context, OpenAI-compatible server.
Pictures are read on the CPU, so the card holds only the text model.

## Results

Measured on a Tesla V100-SXM2 16 GB (PCIe 3.0 x16, no display), Xeon E5-2660 v4, 64 GB RAM, Windows 11.
Speed is writing speed in tokens per second, 512 tokens out, short prompt.

| Model (name for the scripts) | Context | Code | Prose | Technical | 244K prompt | Score |
|---|---|---|---|---|---|---|
| **`q3_k_xxs`** | 1M | **295** | 153 | 231 | 195 | 97.0 |
| `iq3_xxs_512k` | 512K | 266 | 141 | 224 | 184 | 94.9 |
| `iq3_xxs` | 1M | 243 | 119 | 196 | 174 | 94.4 |
| `q4_k_s` | 1M | 204 | 104 | 164 | 150 | 92.6 |

- Prompts are read at 2,000-2,670 tokens per second.
- **Score** is our own test of 7 parts (coding, reasoning, instructions, search, agent, pictures, long context) with
  reasoning on. It is small: one failed task moves it by 1-2 points, so it cannot rank models this close.
- Start with `q3_k_xxs`. It is the fastest and scored highest.

## What you need

- Tesla V100 16 GB with nothing else on it (no display, no other program using the card)
- Windows 10/11 x64, a recent NVIDIA driver, Python 3.10 or newer
- 64 GB RAM (what we tested with)
- Free disk space, on an SSD: 55 GB for `q3_k_xxs`, 57 GB for the IQ3 models, 90 GB for `q4_k_s`

## Run it

```powershell
git clone https://github.com/Abdelhayali/v100_qwen4_35
cd v100_qwen4_35
python prepare.py q3_k_xxs
python run.py q3_k_xxs
```

`prepare.py` downloads the engine (0.6 GB, from this repository's release page), the model, the n-gram table, the drafter
and the picture reader, then converts the model. It skips what is already done, so run it again after a broken download.

`run.py` starts the server at `http://127.0.0.1:8080/v1`. Loading takes 2-3 minutes. Use it like any OpenAI server:

```powershell
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Write a Python function that reverses a linked list.\"}]}'
```

Options for both scripts: `--data D:\qwen4` (where the big files go). For `run.py` also `--port 9000`, `--gpu 1`
(the card's number in `nvidia-smi`, if the V100 is not found by name) and `--no-pictures`.

## Guide for each model

### `q3_k_xxs` - fastest
```powershell
python prepare.py q3_k_xxs
python run.py q3_k_xxs
```
ISTA GSQ-RCO Q3_K_XXS (14.5 GB) with the Q8 n-gram table. All 10,240 experts fit on the card at 1M context.
295 code / 153 prose / 231 technical tok/s. Leaves about 420 MB of the card free.

### `iq3_xxs_512k` - more accurate file, 512K context
```powershell
python prepare.py iq3_xxs_512k
python run.py iq3_xxs_512k
```
ISTA GSQ-RCO IQ3_XXS (15.5 GB). Its experts are bigger, and they all fit only when the context is 512K instead of 1M.
266 / 141 / 224 tok/s.

### `iq3_xxs` - same file, 1M context
```powershell
python prepare.py iq3_xxs
python run.py iq3_xxs
```
At 1M context 8% of the experts stay in RAM, so it is slower: 243 / 119 / 196 tok/s. Same files as `iq3_xxs_512k`,
nothing is downloaded twice.

### `q4_k_s` - largest file
```powershell
python prepare.py q4_k_s
python run.py q4_k_s
```
ISTA GSQ-RCO Q4_K_S (20.9 GB) with the BF16 n-gram table (41 GB). Only 62% of its experts fit on a 16 GB card; the CPU
computes the rest. 204 / 104 / 164 tok/s. This one is not deterministic: the same prompt can give slightly different
wording between runs.

## Check that it runs at full speed

The engine writes `engine-<model>.log` next to the scripts. For `q3_k_xxs` and `iq3_xxs_512k` look for this line:

```
strata verify: window up to 8 tokens ... (100% VRAM resident: zero-doorbell graph)
```

If it is missing, some experts did not fit on the card and speed drops by 10-25%. Close other programs that use the
V100, and do not attach a display to it.

## How the speed was reached

The engine drafts up to 8 tokens with a small drafter, then checks them with the full model in one pass. Checking one
token costs about 22 ms and each extra token only 2 ms, so the fixed cost of a pass decides the speed. Three things cut it:

1. **Nothing but the text model on the card.** A picture model on the same card cost 6 ms per pass. It runs on the CPU here.
2. **Less chat memory on the card** (`--kv-resident 16384`; the rest of the context is in RAM). No loss at long prompts.
3. **Every expert on the card** (`--expert-cache 10240` and a small `--vram-reserve-mib`). The engine then stops asking
   the CPU in every layer which experts to fetch. This step alone took `q3_k_xxs` from 272 to 295 tok/s.

No engine code was changed. The exact settings are in `run.py` and `models.json`.

## Limits

- Prose is about half the speed of code: the drafter guesses prose worse.
- Speeds are from short prompts. At a 244K-token prompt writing is 150-195 tok/s (table above).
- Tested on one machine with Windows. On Linux, build the engine yourself (`build/`).
- Reading a picture on the CPU takes a few seconds (14 threads here).

## Credits

- Engine: [Strata](https://github.com/Niko1221/Strata) (MIT), lab branch
  [cobra91/Strata-DualGPU](https://github.com/cobra91/Strata-DualGPU) at commit a5233a6, built with CUDA 12.9 for Volta
  with one small build fix (`build/cuda12-green-ctx.patch`; build script `build/build-engine.bat`)
- Models: [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- Drafter: RadixArk/Qwen4-35B-A3B-Dflash2 (Apache-2.0), packed to 4 bits by `prepare.py`
- Picture reader: `mmproj-F16.gguf` from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- All test logs: [DualGPU-V100-A4500](https://github.com/Abdelhayali/DualGPU-V100-A4500), folder `results/v100-kernel-20261217`
