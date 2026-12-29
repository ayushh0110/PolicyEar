# Running the reference engines

The reference engines are Kokoro-82M (TTS) and faster-whisper (STT). They need the Hugging Face weights, so they
run on a machine that can fetch them once; after that every step is offline. The first measurement writes
`measure/day1/` (a small bench and the timing of each STT model); the full reference run writes
`measure/bench.json`. Nothing here sends anything anywhere; the only network use is the one-off download in step 2.

Every step is a plain Python command, `python -m policyear.measure --fetch | --run | --pack`, run with the
`.venv-reference` interpreter. Windows runs those directly (no make, no WSL, no tar). On Linux and macOS the make
targets run the same commands.

## What you need

- Windows 10/11, macOS or Linux; 4 or more cores; about 6 GB free disk; about 8 GB free memory for the full
  run (below).
- Python 3.12 (3.11 also works; the package needs 3.11 or later). Not 3.13: kokoro publishes no package for it.
  On Windows: the python.org installer with the `py` launcher ticked, or `winget install Python.Python.3.12`.
- git with this repo checked out. Run every command from the repository root (where `pyproject.toml` is).

## Windows (PowerShell)

No need to activate the venv (so no execution-policy change): every command calls `.venv-reference\Scripts\python`.

1. Build the reference venv (a separate `.venv-reference`, so the sandbox `.venv` stays as it is). torch from PyPI
   is already the CPU build on Windows.

   ```powershell
   py -3.12 -m venv .venv-reference
   .venv-reference\Scripts\python -m pip install --upgrade pip
   .venv-reference\Scripts\python -m pip install -e ".[reference,dev]"
   .venv-reference\Scripts\python -m pip uninstall -y spacy-curated-transformers curated-transformers curated-tokenizers
   ```

   The reference extra pins the versions the first measurement used (see "Versions" below). The last line removes
   a package that kokoro's G2P (misaki) pulls in but never uses, and that fails to import on torch 2.16; if it is
   left in, `--fetch` and `--run` refuse with that same uninstall command.

2. Install spaCy's English model and download the weights once (needs network, about 1.1 GB; what it fetches is
   listed under "What step 2 downloads" below):

   ```powershell
   .venv-reference\Scripts\python -m policyear.measure --fetch
   ```

   `--fetch` allows downloads in its own process only; there is no environment variable to set or remove. If
   huggingface_hub warns that symlinks are not supported, that is harmless: it copies the files instead (Windows
   Developer Mode turns symlinks on and saves the disk space).

3. Run the measurement (offline; about 30 to 60 minutes, see "What step 3 does"):

   ```powershell
   .venv-reference\Scripts\python -m policyear.measure --run
   ```

4. Pack it, if you want to move it to another machine:

   ```powershell
   .venv-reference\Scripts\python -m policyear.measure --pack
   ```

   This writes `measure-day1.zip` (see "What step 4 writes").

Environment variables in PowerShell, if you need them (they last until you close the window):

```powershell
$env:POLICYEAR_CPU_THREADS = "4"     # cap faster-whisper at 4 cores
$env:POLICYEAR_DEBUG = "1"           # show the traceback behind a refusal
Remove-Item Env:POLICYEAR_DEBUG      # turn it off again
```

## Linux and macOS (make)

1. Build the reference venv:

   ```
   make venv-reference
   ```

   This also uninstalls spacy-curated-transformers, as the Windows step 1 explains.

   On Linux without an NVIDIA GPU, add the CPU build of torch, which is about 200 MB instead of several GB:

   ```
   make venv-reference TORCH_INDEX=https://download.pytorch.org/whl/cpu
   ```

   If `python3.12` has another name on your machine: `make venv-reference REF_PYTHON=/path/to/python3.12`.

2. Install spaCy's model and download the weights once: `make fetch-reference`.
3. Run the measurement (offline): `make measure`.
4. Pack it: `make measure-pack`, which writes `measure-day1.zip`.

Without make, the Windows commands work here too, with `.venv-reference/bin/python` in place of
`.venv-reference\Scripts\python` and `python3.12 -m venv` in place of `py -3.12 -m venv`. Environment variables
go in front of the command: `POLICYEAR_CPU_THREADS=4 make measure`.

## What step 2 downloads

First spaCy's `en_core_web_sm` 3.7.1, which Kokoro's English G2P uses: `--fetch` installs spaCy's own wheel
from Hugging Face (`spacy/en_core_web_sm`, file `en_core_web_sm-any-py3-none-any.whl`, pinned to its commit and
sha256) with this venv's pip and `--no-deps` (the wheel asks for spaCy below 3.8 and works with the 3.8 that is
installed). Then Kokoro-82M with the af_heart and am_michael voices and faster-whisper tiny.en, base.en and
small.en. It prints one line for the spaCy model and one per engine it loaded.

If the venv has no pip (one made with `uv venv`), `--fetch` stops and prints the `uv pip install` line to run
instead. To install the model by hand on Windows:

```powershell
.venv-reference\Scripts\python -m pip install --no-deps "https://huggingface.co/spacy/en_core_web_sm/resolve/8fb6f8155286360bf5486fe399e2738d1df7ded2/en_core_web_sm-any-py3-none-any.whl#sha256=86cc141f63942d4b2c5fcee06630fd6f904788d2f0ab005cce45aadb8fb73889"
```

and on Linux or macOS the same with `.venv-reference/bin/python`. Without the model, `--fetch` and `--run` refuse
in one line with that command; they never let kokoro try `spacy download` itself, which needs pip and GitHub and
gave a raw traceback on the first run. After this,
everything runs offline: importing the reference backend sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`
before anything imports huggingface_hub, and every engine load checks that huggingface_hub really is offline, so
`--run` refuses rather than download. Only `--fetch` (or `POLICYEAR_ALLOW_DOWNLOAD=1`) allows downloads.

Kokoro also checks that its eSpeak fallback works and gives phonemes for every word of every carrier name. The
carriers are invented names that are in no dictionary, and without that fallback kokoro would leave them out of
the audio with only a warning. If it refuses here, the message names the cause and the reinstall command.

## What step 3 does

- the walking skeleton on the reference engines: `bench --backend reference --utts 20 --reruns 2 --channels
  clean16k,g711_loss2 --stt-model base.en`, both voices, rate 1.0 (40 clips, about 440 STT decodes);
- the timing run: 100 utterances rendered once (af_heart, rate 1.0), then decoded through G.711 by tiny.en,
  base.en and small.en in turn, one clip at a time, with each model's load time kept out of its seconds per clip.

Expected time: about 30 minutes on a 4-core laptop, up to an hour on a slower one (most of it is small.en on the
timing clips). It ends by printing `timing.json` and the folder it wrote.

## What step 4 writes

`measure-day1.zip`: `measure/day1/` without the .wav files (the transcripts, run files, datasets,
`bench/bench.json` and `timing.json`; a few MB). The audio is not needed: the scoring reads only the transcripts,
and the datasets travel in the zip. (They also regenerate from their seeds: every text file is
written with LF line endings and `.gitattributes` checks the template bank out with LF, so the hashes are the
same on Windows.)

## If something stops it

- Every refusal is one line on stderr naming what is missing and the command that fixes it (no traceback).
  `--run` checks the packages, then every weight file, the spaCy model and a broken spacy-curated-transformers
  before it starts, and lists every gap it finds in one message.
- For a real traceback behind a refusal, set `POLICYEAR_DEBUG=1` (PowerShell: `$env:POLICYEAR_DEBUG = "1"`) and
  run the same command again. Any other error already shows its traceback.
- If step 2 or 3 fails inside kokoro, transformers or misaki, keep the error text as it is and do not change
  versions first. `timing.json` records the installed version of each reference package, so a run can be compared with
  the pins below.
- To keep faster-whisper from using more than N cores, set `POLICYEAR_CPU_THREADS=N` (default: its own default
  of 4 threads). The value is recorded in `timing.json`.

## Versions

The first measurement (Dec 25, Linux, Python 3.12.3) worked with: torch 2.16.0, kokoro 0.9.4, misaki 0.9.4,
transformers 5.27.1, huggingface-hub 2.8.0, faster-whisper 1.2.1, ctranslate2 4.9.5, spacy 3.8.21, thinc 10.0.0,
phonemizer-fork 3.3.2, espeakng-loader 0.2.4, numpy 2.5.5, soundfile 0.14.0 and en_core_web_sm 3.7.1, without
spacy-curated-transformers. `pyproject.toml`'s reference extra pins these, so a new venv installs the same.
torch from PyPI on Linux is the CUDA build (several GB); `TORCH_INDEX` above installs the same version as the
CPU build.

## What comes back out of it

`timing.json` holds seconds per clip for each model on your machine and re-costs the full reference run (the
model-size sweep, the gate runs on base.en and the renders) at those speeds. `bench/bench.json` is the first number
on real speech engines, still at 20 utterances (10 held-out), so it is a plumbing check on Kokoro and Whisper, not a
result; the README's numbers come from `measure/bench.json`, the full run below.

## The full reference run

After the steps above (same venv, weights already fetched), one command runs the whole benchmark: 200 utterances
rendered once each with the voices alternating, base.en on the two gate channels, 5 test reruns on held-out (no
calibration reruns: the gate is the paired sign-flip test at decision time; the shipped `rerun-1` to `rerun-5` on dev
are from the first gate rule and are no longer read), the 7 STT cases on held-out, and the silent-error sweep (base.en
on all four channels, tiny.en and small.en on g711 and g711_snr10, held-out). The single-process timings put it at
about 1.8 h of decoding and rendering on 4 cores (2.2 h with the first rule's 1,000 calibration decodes); with 4
worker processes, each held to one thread on a 4-core machine (the default for `--full`: 4 workers, or one per logical
CPU when there are fewer), the last full run, under the first rule, took 54 minutes.

Memory: every worker is its own process with its own copy of the engine. Peak resident memory of one process,
measured here: Kokoro render 1.8 GB, base.en 0.4 GB, small.en 0.85 GB. So the render step at 4 workers needs about
7.2 GB free. With less free memory, pass `--workers 2` (about 3.6 GB) or `--workers 1`: slower, and use the same
count when you resume.

    make measure-full                                   # Linux and macOS
    .venv-reference\Scripts\python -m policyear.measure --full   # Windows

Run it again with the same `--workers` (or none) when resuming: the thread count each decode ran with is part of
the key a finished decode is kept by, so a different worker count decodes again.

It writes `measure/bench.json` (what the README and its checker read), with `measure/dataset/` and
`measure/runs/` beside it, and prints the tables when it ends: the silent-error table, the sweep, the gate table
with each decision's bootstrap stability, the edge counts and the pre-registered criteria. `make table` (or
`python -m policyear table --bench measure`) prints them again from bench.json; `--entity-weight W` decides the
gates again at another entity weight from the runs on disk, without decoding anything. If it stops (Ctrl-C, a reboot), run the same command again: finished clips and decodes
are kept and only the rest is done. `python -m policyear.measure --pack --out measure` zips it without the .wav
files.

## What ships

`make reproduce` rescores the reference run from its transcripts, so the repository carries the transcripts and
the truth they are scored against, and nothing that needs the engines. Tracked under `measure/` (`.gitignore` lists
it), about 1.8 MB in 259 files:

| what | files | bytes | read by |
| --- | --- | --- | --- |
| `bench.json` (rescored under the current rule, `sign-flip-tarone`, with `provenance`) | 1 | 68,028 | `make reproduce`, `make table`, the reference tests |
| `bench-signflipM.json` (the same runs decided by the sign-flip test with the level split evenly over each gate's metrics, the second rule) | 1 | 65,579 | nobody; the record |
| `bench-sdM.json` (the same runs decided by the first rule, `sd-M`: thresholds from the spread of dev reruns) | 1 | 61,532 | nobody; the record |
| `bench-m4.json` (the bench before the final extractor rescore) | 1 | 41,618 | nobody; the record |
| `full-run.log`, `rescore.log` | 2 | 24,136 | nobody; the record of what each run printed |
| `day1/timing.json` | 1 | 909 | the README checker (CPU count) |
| `dataset/manifest.json`, `dataset/utterances.jsonl` | 2 | 29,754 | the scorer, the README checker (redrawn turns) |
| `dataset/truth/*.json` | 200 | 283,447 | the scorer |
| `runs/*/run.json` | 25 | 10,876 | the scorer and the gate (provenance, splits, channels) |
| `runs/*/transcripts.jsonl` | 25 | 1,268,222 | the scorer |

Not shipped (167 MB in all here): the 200 Kokoro wavs under `dataset/audio/`, the per-clip raw decodes and their
cache keys under `runs/*/clips/` (resume data only; `transcripts.jsonl` holds the same text after post-processing),
and `day1/` apart from `timing.json`. Without the wavs, `policyear rescore` keeps the stored end-of-turn construction
check (`vad_cut_check`, which reads the audio) and recomputes everything else; `make measure-full` renders the wavs
again and recomputes it.

Beside `measure/`, `measure-sealed/bench.json` is the one scored run on the first sealed template bank, under the
first rule (README, Sealed sets), and `measure-sealed-v2/bench.json` and `run.log` are the one run on the second,
under the current rule. Only those files ship: the sealed templates, their
datasets and the transcripts stay out of the repository, so `make reproduce` checks the README's sealed numbers
against those files but cannot rescore them.
