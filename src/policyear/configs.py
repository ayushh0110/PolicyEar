"""Pipeline configurations under test: the base, 7 planted regressions and 4 look-alikes.

These names, kinds and layers are fixed: bench.json, the README's tables and the checks on them use them as keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal


@dataclass(frozen=True)
class PipelineConfig:
    name: str
    resample_to_16k: bool = True                  # False: 8 kHz samples handed to STT declared as 16 kHz
    vad_onset_clip_ms: int = 0                    # >0: zero the first N ms of every speech segment
    # Cut at the first pause measured this long. At 1,200 ms the base keeps every slot, but not always the whole
    # turn: on g711_snr10 the energy VAD measures pauses about 300 ms long (vad.py, threshold under noise) and the
    # base drops the slot-free closer on 17 to 24 of 100 clips at every seed 0 to 10 (bench.json, vad_cut_check).
    end_of_turn_timeout_ms: int = 1200
    lowpass_hz: float | None = None               # "denoiser" low-pass before STT
    beam: Literal["default", "narrow"] = "default"
    vocab_prompt: Literal["base", "none", "extended"] = "base"
    postproc: tuple[str, ...] = field(default=())  # names of postproc functions, applied in order

    @property
    def text_only_change(self) -> bool:
        """True when it differs from base only in postproc, so it reuses base STT output."""
        return bool(self.postproc) and replace(self, name=BASE_NAME, postproc=()) == BASE


@dataclass(frozen=True)
class Case:
    name: str
    kind: Literal["regression", "lookalike"]
    layer: Literal["audio", "decoder", "text"]
    construction: Literal["measured", "by_construction"]
    sanity: bool = False
    note: str = ""


BASE_NAME = "base"
BASE = PipelineConfig(BASE_NAME)

CONFIGS: dict[str, PipelineConfig] = {
    "base": BASE,
    # regressions (must block)
    "no_resample": PipelineConfig("no_resample", resample_to_16k=False),
    "vad_onset_clip": PipelineConfig("vad_onset_clip", vad_onset_clip_ms=250),
    "lowpass_2500": PipelineConfig("lowpass_2500", lowpass_hz=2500.0),
    "beam_narrow": PipelineConfig("beam_narrow", beam="narrow"),
    "no_vocab_prompt": PipelineConfig("no_vocab_prompt", vocab_prompt="none"),
    "repeated_digit_collapse": PipelineConfig("repeated_digit_collapse", postproc=("collapse_repeated_digits",)),
    "zip_int_cast": PipelineConfig("zip_int_cast", postproc=("zip_to_int",)),
    # look-alikes (must pass)
    "vad_end_timeout_short": PipelineConfig("vad_end_timeout_short", end_of_turn_timeout_ms=600),
    "vocab_prompt_extended": PipelineConfig("vocab_prompt_extended", vocab_prompt="extended"),
    "discourse_filter": PipelineConfig("discourse_filter", postproc=("discourse_filter",)),
    "numbers_as_words": PipelineConfig("numbers_as_words", postproc=("numbers_as_words",)),
}

CASES: tuple[Case, ...] = (
    Case("no_resample", "regression", "audio", "measured", sanity=True, note="every gate should block it"),
    Case("vad_onset_clip", "regression", "audio", "measured"),
    Case("lowpass_2500", "regression", "audio", "measured"),
    Case("beam_narrow", "regression", "decoder", "measured"),
    Case("no_vocab_prompt", "regression", "decoder", "measured"),
    Case("repeated_digit_collapse", "regression", "text", "measured"),
    Case("zip_int_cast", "regression", "text", "measured", note="fails the ZIP format check: a non-silent error"),
    # Built as a look-alike: on clean16k, g711 and g711_loss2 the 600 ms cut drops only the slot-free closer (100 of
    # 100 clips each, dev and held-out). On g711_snr10 it is a regression in fact: the energy VAD stretches pauses
    # in noise and the cut drops slot audio on 93 of 100 held-out clips (95 of 100 dev), so PolicyEar's block there
    # is correct and the row cannot test WER against PolicyEar (bench.json, vad_cut_check).
    Case("vad_end_timeout_short", "lookalike", "audio", "measured",
         note="look-alike by design; on g711_snr10 it cuts slot audio (93/100 held-out clips)"),
    Case("vocab_prompt_extended", "lookalike", "decoder", "measured", note="an improvement or a no-op, as measured"),
    Case("discourse_filter", "lookalike", "text", "by_construction", note="cost of a WER gate, by design"),
    Case("numbers_as_words", "lookalike", "text", "by_construction", note="cost of a WER gate, by design"),
)

RERUNS = 5  # unchanged reruns with channel seeds 1..RERUNS; base and every case use seed 0


def requires(config: PipelineConfig) -> tuple[str, ...]:
    """Capabilities the config's change from BASE needs: a subset of ('beam', 'prompt'). The base runs on every
    backend (a backend without a prompt simply ignores it); a case whose change needs a missing capability is n/a."""
    needs = []
    if config.beam != BASE.beam:
        needs.append("beam")
    if config.vocab_prompt != BASE.vocab_prompt:
        needs.append("prompt")
    return tuple(needs)
