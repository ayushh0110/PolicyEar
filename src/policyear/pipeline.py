"""The pipeline under test (system-under-test side): channel -> VAD stages -> denoiser -> resample -> STT ->
post-processors. Reads audio clips and the PUBLIC utterance file only; never truth/.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Sequence
from concurrent.futures import as_completed
from functools import cache
from pathlib import Path

import numpy as np

from policyear.audio import Clip, audio_dir, read_clips, read_wav, write_atomic
from policyear.backends import CPU_THREADS, LABELS, DecodeOptions, STTBackend, get_backends, worker_pool, worker_threads
from policyear.catalogue import load_catalogue, vocab_prompt
from policyear.channel import STT_RATE, apply_channel, lowpass, resample
from policyear.configs import CONFIGS, PipelineConfig, requires
from policyear.dataset import dataset_sha256, read_utterances
from policyear.postproc import POSTPROCESSORS
from policyear.runs import CLIP_OUTPUTS, SPLITS, read_run, unfinish, write_run
from policyear.vad import clip_onsets, end_of_turn

# Maps (STT backend, model, decode options, declared rate, sha256 of the exact samples) to the raw transcript. A bench
# passes one in so an input that is byte-identical to one already decoded (an unchanged rerun on a channel that
# ignores its seed, such as clean16k) is not decoded twice. Only exact repeats hit it; the decoders are deterministic.
SttCache = dict[str, str]


def decode_options(config: PipelineConfig) -> DecodeOptions:
    prompt = None
    if config.vocab_prompt != "none":
        prompt = vocab_prompt(load_catalogue(), extended=config.vocab_prompt == "extended")
    return DecodeOptions(beam=config.beam, prompt=prompt)


def pipeline_audio(audio16: np.ndarray, channel: str, seed: int, config: PipelineConfig) -> tuple[np.ndarray, int]:
    """The samples handed to STT and the rate declared with them (always 16000; with resample_to_16k off, a
    telephony channel's 8 kHz samples go through declared as 16 kHz, which is the no_resample regression)."""
    x, sr = apply_channel(audio16, channel, seed)
    x = end_of_turn(x, sr, config.end_of_turn_timeout_ms)
    if config.vad_onset_clip_ms:
        x = clip_onsets(x, sr, clip_ms=config.vad_onset_clip_ms)
    if config.lowpass_hz is not None:
        x = lowpass(x, sr, config.lowpass_hz)
    if config.resample_to_16k:
        x = resample(x, sr, STT_RATE)
    return np.clip(x, -1.0, 1.0).astype(np.float32), STT_RATE


def apply_postproc(text: str, config: PipelineConfig, asked: tuple[str, ...]) -> str:
    for name in config.postproc:
        text = POSTPROCESSORS[name](text, asked)
    return text


def run_pipeline(
    audio16: np.ndarray, channel: str, seed: int, config: PipelineConfig, stt: STTBackend, asked: tuple[str, ...]
) -> str:
    """One clip through the configured pipeline. Stage order: apply_channel(seed) -> end_of_turn ->
    clip_onsets (if set) -> lowpass (if set) -> resample to 16 kHz (unless resample_to_16k is False, in which case
    the channel-rate samples are passed declared as 16 kHz) -> stt.transcribe -> postproc in order."""
    x, declared = pipeline_audio(audio16, channel, seed, config)
    return apply_postproc(stt.transcribe(x, declared, decode_options(config)), config, asked)


def clip_seed(seed: int, clip_id: str, channel: str) -> int:
    """Per-clip channel seed derived from the run seed, so noise and loss draws differ between clips."""
    return int.from_bytes(hashlib.sha256(f"{seed}:{clip_id}:{channel}".encode()).digest()[:8], "big")


def transcribe_dataset(
    dataset_dir: Path,
    backend: str,
    config: str,
    channels: Sequence[str],
    seed: int,
    out: Path,
    stt_model: str | None = None,
    workers: int = 1,
    from_run: Path | None = None,
    stt_cache: SttCache | None = None,
    splits: Sequence[str] = SPLITS,
) -> Path:
    """Write a run directory (runs.py) over the clips of the utterances on `splits` (the public utterance file says
    which split each is on). Text-only configs reuse the raw STT output of `from_run` (a base run of the same
    backend, channels and seed that holds those splits) and never rerun STT.

    Resumable: each decode's raw output goes to <out>/clips/ with its input key as soon as it returns, and a rerun of
    the same command reuses an output only when its key equals the recomputed one; run.json is written last."""
    started = time.monotonic()
    dataset_dir = Path(dataset_dir)
    cfg = CONFIGS[config]
    channels = tuple(channels)
    splits = tuple(sorted(set(splits)))
    if not splits or not set(splits) <= set(SPLITS):
        raise ValueError(f"splits must be some of {', '.join(SPLITS)}, got {splits}")
    utterances = read_utterances(dataset_dir)
    asked = {u.utt_id: u.asked for u in utterances.values()}
    on_splits = {u.utt_id for u in utterances.values() if u.split in splits}
    _, stt = get_backends(backend, stt_model)
    missing = [cap for cap in requires(cfg) if not getattr(stt, f"supports_{cap}")]
    if missing:
        raise ValueError(f"{config} needs {', '.join(missing)}, which the {backend} STT backend lacks (n/a)")
    out = Path(out)
    unfinish(out)
    if cfg.text_only_change:
        rows, decodes = _from_base_run(dataset_dir, backend, cfg, channels, seed, from_run, asked, on_splits), 0
    else:
        clips = [c for c in read_clips(dataset_dir, backend) if c.utt_id in on_splits]
        rows, decodes = _decode_all(
            dataset_dir, backend, stt_model, stt, cfg, channels, seed, asked, clips, workers, stt_cache, out
        )
    info = {
        "dataset": str(dataset_dir),
        "dataset_sha256": dataset_sha256(dataset_dir),
        "backend": backend,
        "label": LABELS[backend],
        "representative": backend == "reference",
        "config": config,
        "channels": list(channels),
        "seed": seed,
        "stt_model": stt.model,
        "clips": len({r["clip_id"] for r in rows}),
        "splits": list(splits),
        "stt_decodes": decodes,
        "elapsed_s": round(time.monotonic() - started, 3),
    }
    return write_run(out, info, rows)


def _from_base_run(
    dataset_dir: Path,
    backend: str,
    cfg: PipelineConfig,
    channels: tuple[str, ...],
    seed: int,
    from_run: Path | None,
    asked: dict[str, tuple[str, ...]],
    on_splits: set[str],
) -> list[dict]:
    if from_run is None:
        raise ValueError(f"{cfg.name} changes only post-processing; pass from_run (a base run) to reuse its STT output")
    base_info, transcripts = read_run(from_run)
    base_cfg = CONFIGS.get(base_info.config)
    expected = (dataset_sha256(dataset_dir), backend, channels, seed)
    found = (base_info.dataset_sha256, base_info.backend, base_info.channels, base_info.seed)
    if base_cfg is None or base_cfg.postproc or found != expected:
        raise ValueError(f"{from_run} is not a base run of this dataset, backend, channel set and seed")
    held = {utt_id for utt_id, _ in transcripts.values()}
    if not on_splits <= held:
        raise ValueError(f"{from_run} does not hold every utterance of the splits asked for")
    return [
        {"clip_id": clip_id, "utt_id": utt_id, "channel": channel, "text": apply_postproc(text, cfg, asked[utt_id])}
        for (clip_id, channel), (utt_id, text) in transcripts.items()
        if utt_id in on_splits
    ]


def _decode_all(
    dataset_dir: Path,
    backend: str,
    stt_model: str | None,
    stt: STTBackend,
    cfg: PipelineConfig,
    channels: tuple[str, ...],
    seed: int,
    asked: dict[str, tuple[str, ...]],
    clips: list[Clip],
    workers: int,
    stt_cache: SttCache | None,
    out: Path,
) -> tuple[list[dict], int]:
    """Key every clip's STT input by its exact samples; take the raw output from the cache or from this run's own
    per-clip file when the key matches; decode the rest (in worker processes when workers > 1; a worker recomputes
    the input from the clip, which is cheap and deterministic), writing each output as soon as it returns; then
    post-process. Returns the rows and the number of decodes run."""
    options = decode_options(cfg)
    threads = decode_threads(workers)
    signature = stt.decode_signature(threads)  # reads package metadata and the weights cache: once per run
    known = stt_cache if stt_cache is not None else {}
    clip_dir = audio_dir(dataset_dir, backend)
    outputs = out / CLIP_OUTPUTS
    outputs.mkdir(parents=True, exist_ok=True)
    pending: dict[str, tuple[str, str, int]] = {}
    files: dict[str, list[Path]] = {}  # key -> per-clip files still to write
    keyed = []
    for clip in clips:
        wav = str(clip_dir / f"{clip.clip_id}.wav")
        audio16 = read_wav(Path(wav))
        for channel in channels:
            channel_seed = clip_seed(seed, clip.clip_id, channel)
            x, declared = pipeline_audio(audio16, channel, channel_seed, cfg)
            key = _cache_key(stt, options, x, declared, signature)
            path = outputs / f"{clip.clip_id}.{channel}.json"
            saved = _read_output(path, key)
            if saved is not None:
                known.setdefault(key, saved)
            elif key in known:
                _write_output(path, key, known[key])
            else:
                pending.setdefault(key, (wav, channel, channel_seed))
                files.setdefault(key, []).append(path)
            keyed.append((clip, channel, key))
    jobs = [(backend, stt_model, key, wav, channel, s, cfg, options) for key, (wav, channel, s) in pending.items()]
    if workers > 1 and jobs:  # in the pool even for one job, so it decodes with the threads in its key
        with worker_pool(workers, threads) as pool:
            for future in as_completed([pool.submit(_decode_job, job) for job in jobs]):
                _keep(known, files, *future.result())  # written as soon as that decode returns
    else:
        for job in jobs:
            _keep(known, files, *_decode_job(job))
    rows = [
        {"clip_id": clip.clip_id, "utt_id": clip.utt_id, "channel": channel,
         "text": apply_postproc(known[key], cfg, asked[clip.utt_id])}
        for clip, channel, key in keyed
    ]
    return rows, len(jobs)


def _keep(known: SttCache, files: dict[str, list[Path]], key: str, raw: str) -> None:
    known[key] = raw
    for path in files.get(key, []):
        _write_output(path, key, raw)


def _read_output(path: Path, key: str) -> str | None:
    """The raw output saved at path when it was made from exactly this input (same key); None otherwise."""
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None  # written atomically, so only a file from elsewhere can be broken; it is decoded again
    return str(doc["raw"]) if doc.get("key") == key and "raw" in doc else None


def _write_output(path: Path, key: str, raw: str) -> None:
    write_atomic(path, json.dumps({"key": key, "raw": raw}, sort_keys=True, ensure_ascii=False) + "\n")


def decode_threads(workers: int) -> int:
    """Threads each decode runs with: capped per worker process with workers > 1, else POLICYEAR_CPU_THREADS (0,
    the engine's default, when unset)."""
    return worker_threads(workers) if workers > 1 else int(os.environ.get(CPU_THREADS, "0") or 0)


def _cache_key(stt: STTBackend, options: DecodeOptions, x: np.ndarray, declared: int, signature: str) -> str:
    """The STT input key: backend, model, decode options, declared rate, the backend's decode signature (package
    versions, weights revision, fixed settings, threads) and the samples' sha256."""
    digest = hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()
    return f"{stt.name}|{stt.model}|{options.beam}|{options.prompt}|{declared}|{signature}|{digest}"


@cache
def _stt(backend: str, stt_model: str | None) -> STTBackend:
    """One STT engine per process and model (worker processes each load their own)."""
    return get_backends(backend, stt_model)[1]


DecodeJob = tuple[str, str | None, str, str, str, int, PipelineConfig, DecodeOptions]


def _decode_job(job: DecodeJob) -> tuple[str, str]:
    backend, stt_model, key, wav, channel, channel_seed, cfg, options = job
    x, declared = pipeline_audio(read_wav(Path(wav)), channel, channel_seed, cfg)
    return key, _stt(backend, stt_model).transcribe(x, declared, options)
