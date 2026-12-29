# PolicyEar

PolicyEar scores speech-to-text on the values an insurance phone agent must get right (VIN, Medicare number, policy
number, ZIP, date of birth, deductible, amount, carrier), counts wrong values that still pass a format check, and
gates a pipeline change on them in CI. It is measured on synthetic calls with planted truth. To run it in a few
minutes with no model weights, see Quickstart.

## Results

What PolicyEar adds is per-field diagnosis: on the blind second sealed set the planted ZIP bug failed the gate on ZIP
alone, which went from 16% to 67% wrong with none of the new wrong values silent, and 9 of 378 slot values on the gate
channels were silent, wrong yet passing the format check, so an agent would write them to the policy system without
asking again.

Held-out split, faster-whisper `base.en`, Kokoro speech throughout.

The blind test is the second sealed set: caller wording written separately from this code, scored a single time after
I froze the code, with every argument written down first ([SEALED.md](SEALED.md)). On it PolicyEar blocked 4 of 7
planted regressions (`no_resample`, `vad_onset_clip`, `repeated_digit_collapse`, `zip_int_cast`) and 0 of 5 unchanged
reruns. A generic entity-span baseline with no slot catalogue blocked 5 of 7, the same ones plus `lowpass_2500`, also
with 0 of 5 reruns, so on unseen wording PolicyEar is not the stronger regression gate. Its edge over WER and over CER
is the same two text bugs, which I planted. WER and CER, like entity, caught `lowpass_2500`, which PolicyEar missed.
What did carry over is the fix for false blocks: my first rule false-blocked 4 of 5 unchanged reruns on the first
sealed set, and the current rule 0 of 5 on the second.

Second sealed set, every gate:

<!-- table: sealed_v2_summary -->
| gate | planted regressions blocked | unchanged test reruns blocked | measured look-alikes blocked | PolicyEar's edge over it |
| --- | --- | --- | --- | --- |
| PolicyEar | 4/7 | 0/5 | 1/2 | - |
| WER | 3/7 | 0/5 | 1/2 | 2 |
| CER | 3/7 | 0/5 | 1/2 | 2 |
| entity | 5/7 | 0/5 | 1/2 | 0 |
<!-- /table: sealed_v2_summary -->

On the main bank, a re-reading of transcripts I had already seen, PolicyEar is not the stronger gate either. It
blocked 5 of 7 planted regressions (`no_resample`, `vad_onset_clip`, `lowpass_2500`, `repeated_digit_collapse`,
`zip_int_cast`) and 0 of 5 unchanged reruns. The entity-span baseline blocked 6 of 7, the same ones plus
`no_vocab_prompt`, and also 0 of 5 reruns, so PolicyEar has no edge over it on this bank. Over plain WER its only edge
is the ZIP bug; over CER, the two text bugs (the ZIP bug and the collapsed doubled digit), both of which I planted.
Through G.711 with 10 dB noise or 2% packet loss,
base.en got 129 of 428 slot values wrong (53 of 214 on plain G.711), and a failing run names the field that broke and
how: on the ZIP bug, ZIP went from 22% to 68% wrong, and none of the new wrong values were silent. Silent errors are
rare with Whisper base.en here: 4 of 428 slot values were wrong and still passed the format check.

The gates don't run at the same false-block level. They use the same exact test, but on practice data (the dev split
and a small fixture, nothing held-out) PolicyEar falsely blocked 0.8 to 1.2% of unchanged reruns, against 2.5 to 4.7%
for WER, CER and entity, so PolicyEar is the conservative gate. On the main bank WER and CER each falsely blocked 1 of
5 unchanged reruns, PolicyEar and entity none. There PolicyEar's miss of `no_vocab_prompt` comes from testing each
field on its own: carrier got worse (from 4 to 10 wrong) but reached only p 0.078 against a level of 0.0167 (K 3, see
Baselines), while entity, which pools every span into a single error rate, blocked it.

How I got here. My first rule set a threshold per metric from the spread of 6 dev draws (the base and 5 calibration
reruns). It passed every unchanged rerun on the main bank, then false-blocked 4 of 5 on the first sealed set, which I
scored a single time after freezing the code. I replaced it with an exact paired sign-flip test at decision time,
utterance by utterance, which needs no calibration reruns. Splitting its level evenly over PolicyEar's 9 metrics made
PolicyEar too strict, so the gates now combine their metrics by Tarone's method, which keeps false blocks at or under
5% by construction. Its correction counts only the metrics that changed in enough calls to be significant at all
(see Baselines). I picked that combination on practice data only (the dev split and a fixture), by a criterion I
wrote down before looking at any candidate's numbers. The main-bank numbers here are a re-reading of transcripts I had
already seen under the earlier rules, not a fresh test; the second sealed set, scored a single time after I froze the
code again, is the real test, and its result leads this section (details under Sealed sets, below).

Main bank, every gate:

<!-- table: summary -->
| gate | planted regressions blocked | unchanged test reruns blocked | measured look-alikes blocked | PolicyEar's edge over it |
| --- | --- | --- | --- | --- |
| PolicyEar | 5/7 | 0/5 | 1/2 | - |
| WER | 4/7 | 1/5 | 1/2 | 1 |
| CER | 3/7 | 1/5 | 1/2 | 2 |
| entity | 6/7 | 0/5 | 1/2 | 0 |
<!-- /table: summary -->

At least 10 to 13% of the 129 wrong values are this extractor's misses on values Whisper wrote correctly. Of the 125
that were not silent, 89 failed the format check and 36 never came out, so an agent would ask again. 21 of the 129 are
a doubled digit or letter that came out single.

The look-alike that shortens the end-of-turn timeout was meant to cut only the closer, and it did not test that: in
noise the pipeline's VAD cut slot audio on 93 of 100 clips.

Every call is synthetic: two Kokoro voices reading generated turns, sent through simulated phone channels. These are
not production accuracy numbers.

Words I use:

- **Silent** error: a wrong value that still passes its slot's format check (VIN check digit, MBI per-position format,
  ZIP prefix table, date validity), so an agent would write it to the policy system without asking again.
- **Dev and held-out**: the caller-turn templates are split by template id into a dev half and a held-out half,
  which share no wording. I developed the extractor's rules on dev transcripts only and chose the gate rule on dev and
  a separate fixture; every number above is on held-out (each sealed set's on its own held-out half).
- **Regression and look-alike**: each case is a change to the pipeline under test. A regression should change slot
  values, so a gate should block it. A look-alike should leave every slot value as it was, so a gate should pass it,
  and a block there is a false alarm.
- **Unchanged rerun**: the base settings run again with another channel-noise seed. A gate that blocks it raises a
  false alarm.
- **Closer**: the slot-free last sentence of a caller's turn ("that's all, thanks").
- **Sealed set**: an independent bank of templates, written by a separate session from the template format alone,
  without access to the extractor, the format checks or the dev and held-out wordings. It stays out of this repo (its
  sha256 and the pre-registered command are in [SEALED.md](SEALED.md)) and is scored a single time, after the code is
  frozen, with every argument written down before the run. The first (v1) scored the first gate rule; the second (v2)
  scores the current rule.

## Quickstart

Python `3.11` or `3.12`, run from this directory (where `pyproject.toml` is). Nothing in this section needs model
weights, audio or a GPU. I ran it on Linux; the PowerShell lines are the same commands, written for Windows but not yet
tried there.

Install the package with the small sandbox engines and the test tools (PyPI only):

```sh
make venv                     # Linux, macOS: python3 -m venv .venv && .venv/bin/pip install -e '.[sandbox,dev]'
make test                     # the package's unit tests
```

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[sandbox,dev]"
.venv\Scripts\python -m pytest -q tests
```

Gate a change on the shipped Whisper transcripts, which takes seconds. The base run, the unchanged reruns and the
planted regressions are all in `measure/runs/`:

```sh
.venv/bin/python -m policyear gate --baseline-run measure/runs/base --candidate-run measure/runs/zip_int_cast
#   slot zip error 0.2167 -> 0.6833 ... BLOCK; verdict: REGRESSION, exit 1
.venv/bin/python -m policyear gate --baseline-run measure/runs/base --candidate-run measure/runs/test-10
#   an unchanged rerun: pass, exit 0
.venv/bin/python -m policyear gate --baseline-run measure/runs/base --candidate-run measure/runs/test-10 --metric wer
#   the WER gate false-blocks the same rerun: exit 1
```

On Windows use `.venv\Scripts\python` in place of `.venv/bin/python`.

Run the whole benchmark end to end (generate, render, channels, decode, score, gate every case) on toy engines. The
fixture backend is a tone modem, not speech, and finishes in seconds; the sandbox backend is eSpeak NG and PocketSphinx
and takes several minutes on a laptop CPU. Their numbers check the plumbing; they say nothing about real STT.

```sh
.venv/bin/python -m policyear bench --backend fixture --utts 40 --reruns 2 --channels clean16k,g711_loss2 \
    --workers 4 --out build/fixture
make skeleton                 # the same with --backend sandbox --out build/skeleton (Windows: run that line)
```

Check every number in this README against the shipped benches (about a minute and a half):

```sh
make reproduce
```

```powershell
.venv\Scripts\python -m policyear rescore --bench measure --out build\reproduce\bench.json --check
.venv\Scripts\python -m policyear check-readme --readme README.md --bench measure\bench.json `
    --timing measure\day1\timing.json --sealed measure-sealed\bench.json
```

The real engines (`Kokoro-82M` and faster-whisper) need a separate venv and a first-time weight download, then run
offline: [MEASURE.md](MEASURE.md) has the steps for Windows, Linux and macOS, and Reproduce below has the full run.

## The gate table

Each row is a case, decided by four gates on the held-out split, both gate channels pooled (`g711_snr10`,
`g711_loss2`). Every gate uses the same rule (see Baselines): it pairs the base run and the candidate utterance by
utterance and tests the change at decision time, so nothing is calibrated. The unchanged reruns are 5 test reruns on
held-out (channel seeds 6 to 10), each against the same base.

<!-- table: gate -->
| case | kind | layer | PolicyEar | WER | CER | entity | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `no_resample` | regression | audio | **BLOCK** | **BLOCK** | **BLOCK** | **BLOCK** | every gate should block it |
| `vad_onset_clip` | regression | audio | **BLOCK** | **BLOCK** | **BLOCK** | **BLOCK** |  |
| `lowpass_2500` | regression | audio | **BLOCK** | **BLOCK** | **BLOCK** | **BLOCK** |  |
| `beam_narrow` | regression | decoder | pass | pass | pass | pass |  |
| `no_vocab_prompt` | regression | decoder | pass | pass | pass | **BLOCK** |  |
| `repeated_digit_collapse` | regression | text | **BLOCK** | **BLOCK** | pass | **BLOCK** |  |
| `zip_int_cast` | regression | text | **BLOCK** | pass | pass | **BLOCK** | fails the ZIP format check: a non-silent error |
| `vad_end_timeout_short` | lookalike | audio | **BLOCK** | **BLOCK** | **BLOCK** | **BLOCK** | look-alike by design; on g711_snr10 it cuts slot audio (93/100 held-out clips) |
| `vocab_prompt_extended` | lookalike | decoder | pass | pass | pass | pass | an improvement or a no-op, as measured |
<!-- /table: gate -->

`vad_end_timeout_short` is a look-alike by design only: on `g711_snr10` the pipeline's energy VAD cuts slot audio on
93 of 100 held-out clips, so it is a regression in fact there and PolicyEar's block is correct. This row cannot test
WER against PolicyEar, and this run neither shows nor rules out that WER blocks a closer cut that PolicyEar passes.
Per-channel counts are under Limitations.

PolicyEar's side of each measured row: K, the level each testable metric had to reach, what blocked, and the
smallest p among the metrics that did not block (untestable: it moved in too few utterances to reach the level):

<!-- table: policyear_k -->
| case | K | level (0.05 / K) | PolicyEar blocked on | smallest p that did not block |
| --- | --- | --- | --- | --- |
| `no_resample` | 9 | 0.00556 | vin, mbi, policy_number, zip, dob, deductible, amount, carrier, silent total | - |
| `vad_onset_clip` | 8 | 0.00625 | vin, mbi, policy_number, zip, dob, amount, carrier, silent total | deductible 0.031 (untestable) |
| `lowpass_2500` | 4 | 0.0125 | vin | silent total 0.062 |
| `beam_narrow` | 1 | 0.05 | - | silent total 0.062 (untestable) |
| `no_vocab_prompt` | 3 | 0.0167 | - | carrier 0.078 |
| `repeated_digit_collapse` | 2 | 0.025 | vin, policy_number | zip 0.031 (untestable) |
| `zip_int_cast` | 1 | 0.05 | zip | dob 0.5 (untestable) |
| `vad_end_timeout_short` | 6 | 0.00833 | policy_number, zip, dob, deductible, amount, carrier | mbi 0.016 (untestable) |
| `vocab_prompt_extended` | 1 | 0.05 | - | silent total 0.5 (untestable) |
<!-- /table: policyear_k -->

By design, not measured: two text-layer rewrites that leave every slot value as it was. They show what a WER gate
costs and count toward no edge.

<!-- table: by_design -->
| case | kind | layer | PolicyEar | WER | CER | entity | note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `discourse_filter` | lookalike | text | pass | **BLOCK** | **BLOCK** | **BLOCK** | cost of a WER gate, by design |
| `numbers_as_words` | lookalike | text | pass | pass | pass | pass | cost of a WER gate, by design |
<!-- /table: by_design -->

Stability: the share of 20 utterance-level bootstrap resamples of the held-out split that reach the same decision,
base and candidate resampled together, each decided by the same test. It is a stability figure, not independent
trials, and it leans toward blocking: a resample repeats utterances, and the test counts each copy as its own unit, so
a pass close to the bar can read as unstable.

<!-- table: stability -->
| case | PolicyEar | WER | CER | entity |
| --- | --- | --- | --- | --- |
| `no_resample` | 20/20 | 20/20 | 20/20 | 20/20 |
| `vad_onset_clip` | 20/20 | 20/20 | 20/20 | 20/20 |
| `lowpass_2500` | 18/20 | 20/20 | 20/20 | 20/20 |
| `beam_narrow` | 12/20 | 19/20 | 10/20 | 10/20 |
| `no_vocab_prompt` | 15/20 | 19/20 | 18/20 | 14/20 |
| `repeated_digit_collapse` | 20/20 | 18/20 | 18/20 | 20/20 |
| `zip_int_cast` | 20/20 | 20/20 | 20/20 | 20/20 |
| `vad_end_timeout_short` | 20/20 | 20/20 | 20/20 | 20/20 |
| `vocab_prompt_extended` | 20/20 | 19/20 | 19/20 | 19/20 |
| `discourse_filter` | 20/20 | 20/20 | 20/20 | 20/20 |
| `numbers_as_words` | 20/20 | 20/20 | 20/20 | 20/20 |
<!-- /table: stability -->

False blocks on unchanged reruns. I ran `policyear gate` on each rerun again: the WER and CER blocks are both on
`test-10`.

<!-- table: reruns -->
| gate | unchanged test reruns blocked | passed | no verdict |
| --- | --- | --- | --- |
| PolicyEar | 0/5 | 5/5 | 0/5 |
| WER | 1/5 | 4/5 | 0/5 |
| CER | 1/5 | 4/5 | 0/5 |
| entity | 0/5 | 5/5 | 0/5 |
<!-- /table: reruns -->

Edge, measured rows only: regressions only PolicyEar blocks plus measured look-alikes only the baseline blocks.

<!-- table: edges -->
| baseline | edge | regressions only PolicyEar blocks | regressions only the baseline blocks | look-alikes only the baseline blocks | look-alikes only PolicyEar blocks |
| --- | --- | --- | --- | --- | --- |
| vs WER | 1 | 1 | 0 | 0 | 0 |
| vs CER | 2 | 2 | 0 | 0 | 0 |
| vs entity | 0 | 0 | 1 | 0 | 0 |
<!-- /table: edges -->

Ties, where PolicyEar and all three baselines decide alike, are left out of the edge:

<!-- table: ties -->
| tie | rows | cases |
| --- | --- | --- |
| regression, all block | 3 | `no_resample`, `vad_onset_clip`, `lowpass_2500` |
| regression, all miss | 1 | `beam_narrow` |
| look-alike, all block | 1 | `vad_end_timeout_short` |
| look-alike, all pass | 1 | `vocab_prompt_extended` |
<!-- /table: ties -->

## Silent errors: Whisper base.en + this extractor

Every number here measures Whisper and this extractor together. "Extractor lost a value Whisper wrote" is roughly a
lower bound: a simple reading that shares no code with the extractor found the true value in the transcript. It
misses values Whisper wrote in an unusual form, and on borderline readings (`$2.50` for a `250` deductible) it can
also count a value the extractor was right to skip.

<!-- table: silent -->
| run | split | channel | slot values | wrong | silent | silent, extractor-caused | extractor lost a value Whisper wrote (lower bound) | a doubled character collapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base | held-out | `g711_snr10` | 214 | 80 | 3 | 0 | 6 (8%) | 7 |
| base | held-out | `g711_loss2` | 214 | 49 | 1 | 0 | 7 (14%) | 14 |
| base | dev | `g711_snr10` | 204 | 74 | 10 | 0 | 11 (15%) | 7 |
| base | dev | `g711_loss2` | 204 | 48 | 1 | 0 | 9 (19%) | 12 |
| sweep | held-out | `g711` | 214 | 53 | 1 | 0 | 7 (13%) | 16 |
| sweep | held-out | `clean16k` | 214 | 55 | 1 | 0 | 6 (11%) | 14 |
<!-- /table: silent -->

By slot type, held-out, both gate channels:

<!-- table: by_type -->
| slot | values | correct | silent | detectable | missing | extractor lost it |
| --- | --- | --- | --- | --- | --- | --- |
| vin | 58 | 16 | 1 | 23 | 18 | 1 |
| mbi | 46 | 17 | 2 | 22 | 5 | 7 |
| policy_number | 66 | 31 | 0 | 33 | 2 | 0 |
| zip | 60 | 47 | 0 | 11 | 2 | 1 |
| dob | 60 | 54 | 0 | 0 | 6 | 4 |
| deductible | 38 | 38 | 0 | 0 | 0 | 0 |
| amount | 40 | 40 | 0 | 0 | 0 | 0 |
| carrier | 60 | 56 | 1 | 0 | 3 | 0 |
| all | 428 | 299 | 4 | 89 | 36 | 13 |
<!-- /table: by_type -->

Model size, held-out. `base.en` ran on every channel; `tiny.en` and `small.en` only on a sample (`g711` and
`g711_snr10`, 100 clips each).

<!-- table: models -->
| model | channel | run on | wrong | silent | digit values that needed a join | of those right |
| --- | --- | --- | --- | --- | --- | --- |
| base.en | `clean16k` | every channel | 55/214 | 1/214 | 54/115 | 29 |
| base.en | `g711` | every channel | 53/214 | 1/214 | 53/115 | 29 |
| base.en | `g711_snr10` | every channel | 80/214 | 3/214 | 47/115 | 19 |
| base.en | `g711_loss2` | every channel | 49/214 | 1/214 | 53/115 | 31 |
| small.en | `g711` | sample | 26/214 | 2/214 | 45/115 | 40 |
| small.en | `g711_snr10` | sample | 53/214 | 4/214 | 40/115 | 25 |
| tiny.en | `g711` | sample | 56/214 | 6/214 | 65/115 | 43 |
| tiny.en | `g711_snr10` | sample | 96/214 | 9/214 | 56/115 | 19 |
<!-- /table: models -->

Whisper splits IDs into groups (`KG, 5598, 4635`, `1-6-1-3`, both from dev transcripts). The extractor joins numerals
separated only by a comma, hyphen, decimal point or space inside a digit-type slot, and reads "double X" as XX. How
often a value depended on a join, base run, held-out ("space" also counts a sentence break between numerals):

<!-- table: joins -->
| channel | slot | values | needed a join | of those right | joins by kind |
| --- | --- | --- | --- | --- | --- |
| `g711_loss2` | mbi | 23 | 9 | 7 | comma 1, hyphen 6, space 2 |
| `g711_loss2` | policy_number | 33 | 29 | 16 | comma 22, decimal 1, hyphen 5, repeat 3, space 2 |
| `g711_loss2` | vin | 29 | 10 | 6 | comma 5, decimal 1, hyphen 8, space 1 |
| `g711_loss2` | zip | 30 | 5 | 2 | hyphen 5, repeat 1 |
| `g711_snr10` | mbi | 23 | 8 | 2 | comma 2, decimal 1, hyphen 5, space 1 |
| `g711_snr10` | policy_number | 33 | 25 | 10 | comma 17, decimal 1, hyphen 8, repeat 1, space 3 |
| `g711_snr10` | vin | 29 | 7 | 2 | comma 2, hyphen 6, repeat 1 |
| `g711_snr10` | zip | 30 | 7 | 5 | hyphen 6, repeat 1, space 1 |
<!-- /table: joins -->

## Baselines

All the gates score the same clips and decide by the same rule.

- **Normalised WER and CER**: jiwer over Whisper's standard English normaliser. That normaliser re-reads numerals as
  numbers, so `06632` and `6632` compare equal, and WER and CER cannot see a dropped leading zero.
- **Entity gate** (entity-weighted WER and entity error rate): my implementation, in the spirit of the entity metrics
  STT vendors describe, not a vendor's code. Spans are digit tokens, upper-case runs and mid-sentence capitalised words
  of the written reference, weighted 3 inside spans. Both sides go through a digit-preserving normaliser (Whisper's
  with numerals hidden from its number step), so a dropped zero inside an entity is an entity error.
- **PolicyEar**: slot error rate for each of the 8 slot types plus the pooled silent rate.

The rule, for every gate. Pair the base run and the candidate utterance by utterance, both gate channels of a clip
pooled into a single unit, take each metric's change in every utterance, and run an exact paired sign-flip test on those
changes that counts only a rise (an enumeration, not a sample). Nothing is calibrated beforehand. A gate combines its
metrics by Tarone's method: a metric that moved in n utterances can reach `p = 2^-n` at best, whatever the signs, and K
is the smallest number from 1 to M such that at most K of the gate's metrics can reach 0.05 / K. Those metrics block at
p ≤ 0.05 / K, the rest can't block, and a gate blocks when any metric blocks. M bounds K: PolicyEar 9 (the 8 slot types
and the silent total), WER 1, CER 1, entity 2. Under an unchanged rerun this keeps a gate's false-block rate at or under
5% on any bank. A slot type with fewer than 10 held-out values is blind, and so is any metric with fewer than 5
utterances that have room to get worse.

What a slot type needs to block, with no utterance better: 5 utterances worse at K 1, 6 at K 2 or 3, 7 at K 4 to 6,
8 at K 7 to 9. A field that breaks in a handful of calls blocks; a change spread thinly over several fields can pass
every per-field test while a pooled score like entity's blocks. That is the price of naming the field.

## Pre-registered criteria

Before any number existed, I wrote down what would count as a success and what as a failure. Judged from the bench:

<!-- table: criteria -->
| pre-registered criterion | status | from the bench |
| --- | --- | --- |
| success: PolicyEar blocks ≥ 6 of 7 regressions | not met | PolicyEar blocks 5 of 7: no_resample, vad_onset_clip, lowpass_2500, repeated_digit_collapse, zip_int_cast |
| success: PolicyEar blocks 0 of 5 unchanged reruns | **met** | PolicyEar passed all 5 unchanged reruns with a verdict |
| success: normalised WER misses ≥ 3 of the 6 non-sanity regressions | **met** | normalised WER misses (passes) 3 of 6: beam_narrow, no_vocab_prompt, zip_int_cast |
| success: entity-weighted misses at least one regression PolicyEar blocks | not met | regressions PolicyEar blocks and entity passes: none |
| success: WER blocks vad_end_timeout_short and PolicyEar passes it | not met | vad_end_timeout_short: wer blocks, PolicyEar blocks |
| success: on G.711, ≥ 20% of MBI, DOB, deductible and carrier errors are silent | not met | base.en g711: 0 of 14 errors silent (0%; mbi 0/13, dob 0/1, deductible 0/0, carrier 0/0) |
| failure: entity-weighted ties on every regression and no measured look-alike splits the gates | not met | entity ties PolicyEar on 6 of 7 regressions; measured look-alikes where a baseline and PolicyEar differ: none |
| failure: some gate misses the no_resample sanity case | not met | no_resample passed by: no gate |
| failure: PolicyEar blocks an unchanged rerun at its own threshold | not met | PolicyEar passed all 5 unchanged reruns with a verdict |
| failure: base.en slot error rate on G.711 near zero (&lt; 2%) | not met | base.en g711: Whisper + extractor slot error rate 53/214 = 24.8% |
<!-- /table: criteria -->

The criteria keep the wording I wrote before the first run. There is no threshold now, so "at its own threshold" means
by the gate's own rule. Some rows need a closer read. WER misses 3 of 6, but 1 of the 3 is `beam_narrow`, which every
gate misses. The failure row "entity-weighted ties on every regression" reads not met only because entity did better: it
ties PolicyEar on 6 of 7 regressions and blocks the other, `no_vocab_prompt`, which PolicyEar passes.

## Limitations

- **Synthetic speech, simulated phones.** `Kokoro-82M` voices `af_heart` and `am_michael`, 50 clips each per split,
  a single render each at rate 1.0, through G.711 mu-law with seeded white noise or packet loss. Real callers are
  harder: accents, crosstalk, real codecs and lines. Turns whose clip would pass 28 s were redrawn (10 of 200), which
  removes the longest readings real calls have.
- **The text bugs are planted, and PolicyEar's whole edge over WER and CER rests on them.** `repeated_digit_collapse`
  and `zip_int_cast` are bugs I wrote into the post-processing on purpose. The templates and the other cases come from
  the same project as the gate, so they test the failure modes I thought of; a real post-processing bug may look
  different.
- **`vad_end_timeout_short` is a regression on `g711_snr10`.** The VAD's threshold sits halfway between the clip's
  quiet-frame and loud-frame levels, so under 10 dB noise it rises into weak word edges and every pause measures
  long. The 600 ms cut then lands inside the slots. Checked on the rendered wavs, at the run's channel seed 0:

  <!-- table: vad -->
  | channel | split | 600 ms: clips losing slot audio (slot segments) | 600 ms: closer or filler only | 600 ms: uncut | 1,200 ms (base): clips losing slot audio | 1,200 ms (base): closer or filler only |
  | --- | --- | --- | --- | --- | --- | --- |
  | `clean16k` | dev | 0 (0) | 100 | 0 | 0 | 0 |
  | `clean16k` | held-out | 0 (0) | 100 | 0 | 0 | 0 |
  | `g711` | dev | 0 (0) | 100 | 0 | 0 | 0 |
  | `g711` | held-out | 0 (0) | 100 | 0 | 0 | 0 |
  | `g711_loss2` | dev | 0 (0) | 100 | 0 | 0 | 0 |
  | `g711_loss2` | held-out | 0 (0) | 100 | 0 | 0 | 0 |
  | `g711_snr10` | dev | 95 (323) | 5 | 0 | 0 | 18 |
  | `g711_snr10` | held-out | 93 (315) | 7 | 0 | 0 | 24 |
  <!-- /table: vad -->

  The base itself drops the closer on `g711_snr10` on 21 to 24 of 100 held-out clips at every channel seed from 0 to
  10, so WER, CER and entity compare against a partly cut base there. A per-channel gate on `g711_loss2` alone, where
  the cut is clean, is a post-hoc diagnostic and is not reported as the criterion.
- **PolicyEar's misses come from testing each field on its own.** On `no_vocab_prompt` carrier went from 4 to 10
  wrong, short of the level at K 3, and entity's pooled span rate blocked it. `beam_narrow` moved policy_number from
  35 to 41 wrong, and every gate passed it. `lowpass_2500` blocked on VIN alone, close to the bar (18 of 20
  resamples). Change per slot type and p for each, held-out, both gate channels:

  <!-- table: misses -->
  | slot | base errors | `lowpass_2500` | `beam_narrow` | `no_vocab_prompt` |
  | --- | --- | --- | --- | --- |
  | vin | 42 | +8, p 0.0078 | +0, untestable | +2, p 0.34 |
  | mbi | 29 | +3, untestable | +3, untestable | +1, untestable |
  | policy_number | 35 | +6, p 0.11 | +6, p 0.091 | -5, p 1 |
  | zip | 13 | -2, untestable | -2, untestable | -5, untestable |
  | dob | 6 | -2, p 1 | -2, untestable | -4, untestable |
  | deductible | 0 | +1, untestable | +0, untestable | +0, untestable |
  | amount | 0 | +1, untestable | +2, untestable | +1, untestable |
  | carrier | 4 | +2, untestable | +1, untestable | +6, p 0.078 |
  | all | 129 | +17 | +8 | -4 |
  | K (level) | - | 4 (0.0125) | 1 (0.05) | 3 (0.0167) |
  <!-- /table: misses -->
- **A single base for every rerun.** The unchanged reruns share the same base run, so their verdicts are not independent
  trials: a quirk of the base can show up in several reruns together.
- **The ZIP prefix table is unverified.** `data/zip_prefixes.json` is typed from memory and not checked against the
  USPS list, and it decides whether a wrong ZIP of the right length counts as silent. The base.en held-out numbers do
  not depend on it: every wrong held-out ZIP there was missing (2) or the wrong length (11), which the format check
  catches without the table. These do depend on it: 1 of tiny.en's 6 silent values on `g711` and 1 of its 9 on
  `g711_snr10` are ZIPs, and so is 1 of the 10 silent values on dev `g711_snr10`. Some other wrong dev ZIPs have the
  right length too, so the table alone decides them. Quote no ZIP silent count until the table is checked.
- **The extractor is part of what is measured**, and it has known gaps with dates. The benchmark never asks for a
  date of birth together with an ID number, so these show in turns I constructed and in a counterfactual over the
  real transcripts, not in the tables above:
  - a run of digits in MMDDYYYY shape with no date separators, written as a single numeral or split by a space, with
    no cue word, is read as a date of birth that passes the validator, even when it is another number (`It's
    05121987`, `It is 0512 1987`): silent;
  - a run split by commas or hyphens (`1002-1960`, `0521, 2004`) is read as a date only after a birth word with no
    other number's cue in between, but a cue that is not on the list (license, confirmation, reference, ticket,
    order, card, social) still lets it read: silent;
  - a slash or hyphen date is not read when another number's cue comes shortly before it, even across a sentence
    break, and even when the birth word comes after the date; it comes out missing, not silent;
  - a slash or hyphen date is not read when an ID piece is joined to it, and a filler "oh" before the date (`Date of
    birth, oh, 03-03-1958`) or the second word of a hyphenated year counts as such a piece. Real callers say "oh" all
    the time. These come out missing, not silent;
  - with no cue in reach, any number in date shape is still read as a date of birth (`My license is 05-12-1987`):
    silent;
  - spoken month-and-day dates with no separators (`twelve oh five nineteen eighty seven`) have no guard, so after
    another number's cue they are still read as a date of birth: silent.
- **Held-out is not blind.** I saw the held-out wording early in the build, and I had seen the main bank's held-out
  results under the earlier gate rules before choosing the current rule (on dev and fixture data only). The blind
  numbers are the sealed sets' (below).
- **CPU only.** The reference run used int8 faster-whisper on a 4-CPU cloud sandbox (timing below), not a GPU, and
  not the streaming STT a phone agent runs.

## Timing

The full reference run, on 4 CPUs (`make measure-full`, 4 workers):

<!-- table: timing -->
| step | STT decodes | seconds |
| --- | --- | --- |
| Kokoro render | 200 renders | 809 |
| base, both splits | 400 | 186 |
| calibration reruns (dev; the first rule only) | 1000 | 524 |
| test reruns (held-out) | 1000 | 522 |
| cases (held-out; text cases decode nothing) | 1400 | 747 |
| silent-error sweep | 600 | 415 |
| whole run, with scoring and the bootstrap | 4400 decodes | 3254 |
<!-- /table: timing -->

This is the last full run, made under the first rule, so it also decoded 1,000 calibration reruns that the current
gate doesn't need. Without that stage the same run takes about 46 minutes.

## Reproduce

```sh
make venv          # .venv with the core, sandbox and dev extras (PyPI only)
make reproduce     # rescore the shipped transcripts, compare with measure/bench.json, check this README
```

`make reproduce` reads `measure/runs/*/transcripts.jsonl` and the dataset's truth files, scores every run again
(`policyear rescore`), checks that every gate decision, table and count equals the shipped `measure/bench.json`, then
runs `make check-readme`, which checks every number in this file, and the sentences bound to them, against the bench.
It needs no model weights and no audio. The wavs do not ship, so the end-of-turn table under Limitations and the
timings are kept as measured, not recomputed.

To regenerate the audio and transcripts too (needs `python3.12` and the Hugging Face weights, then runs offline):

```sh
make venv-reference fetch-reference
make measure-full
```

The last `make measure-full`, with the first rule's calibration reruns, took about 54 minutes on 4 CPUs; it resumes
where it stopped. `measure/bench.json` records in `provenance` the commit that decoded the transcripts and the commit
and package-source sha256 that scored them.

## Use it on your own STT

Your STT plugs in through a small adapter: any object with `name`, `model`, `supports_beam`, `supports_prompt`,
`transcribe(audio, sample_rate, options)` and `decode_signature()`, returned by a factory you name as
`module:factory` ([backends/external.py](src/policyear/backends/external.py) has the protocol;
[examples/adapter/whisper_adapter.py](examples/adapter/whisper_adapter.py) is a runnable example). It decodes the same
Kokoro renders through the same channels, VAD and post-processing as the reference engines.

What I have run: under the first gate rule, the faster-whisper adapter gave transcripts identical to the shipped
reference base run on 200 of 200 held-out gate-channel clips, and `policyear gate` passed it; I have not rerun the
adapter since the rule changed. Under the current rule the PolicyEar gate (`policyear gate`) exits `0` on every shipped
unchanged rerun and `1` on the planted ZIP bug. What I have not: no STT other than Whisper has been through the adapter, and the
GitHub Actions workflow in `examples/ci/` has never run.

To try the gate on a fresh clone, with nothing to render or decode: the gate needs only the base run and the
candidate (it calibrates nothing), and the shipped runs include the planted ZIP bug:

```sh
make venv
PYTHONPATH=src .venv/bin/python -m policyear gate --baseline-run measure/runs/base \
    --candidate-run measure/runs/zip_int_cast   # REGRESSION, exit 1
```

For your own STT, the renders come first, since the wavs do not ship (about 13.5 minutes on 4 CPUs):

```sh
make venv-reference fetch-reference
.venv-reference/bin/python -m policyear render --dataset measure/dataset --backend reference --rates 1.0 \
    --alternate-voices --workers 4
```

On the same 4-CPU machine, with a single thread per worker, this reproduced the shipped renders byte for byte on the
clips I checked; with another thread count per worker the audio differs slightly. So keep the renders, and run the base
and every candidate on the same renders.

Then a base run of your current STT on both splits (no reruns: the gate pairs base and candidate utterance by
utterance and tests the differences at decision time):

```sh
ADAPTER="--dataset measure/dataset --backend external --stt-model my_adapter:factory --config base \
    --channels g711_snr10,g711_loss2"
export PYTHONPATH=src:path/to/your/adapter
python -m policyear transcribe $ADAPTER --out ci/base
```

Then each change: transcribe held-out with the candidate settings and gate it against the base, on the same dataset:

```sh
python -m policyear transcribe $ADAPTER --split heldout --out build/candidate
python -m policyear gate --baseline-run ci/base --candidate-run build/candidate
```

`policyear gate` exits `0` on pass, `1` on a regression and `2` when it cannot decide (another dataset, a missing clip, a
blind gate). [examples/ci/policyear-gate.yml](examples/ci/policyear-gate.yml) sketches the same gate as a GitHub
Actions job on pull requests, with the dataset and base run kept on the main branch; it is untested.

## Sealed sets

Each sealed bank is defined under Words I use. For each I wrote the command and every argument down before the run
([SEALED.md](SEALED.md) has them, with each bank's sha256, who wrote it and the frozen code's hash), ran it a single
time from frozen code, and report it as it came out. Each run's `bench.json` ships; the templates, the datasets and
the transcripts do not, so `make check-readme` checks the numbers below against those files, but nothing here can
rescore them. Each bank splits into its own dev and held-out halves by template id. In the tables,
`sd-M` names the first rule (a threshold per metric from the spread of dev draws) and `sign-flip-tarone` the current
rule (the sign-flip test, metrics combined by Tarone's method).

### Sealed set v2: the test of the current rule

I scored v2 a single time, as pre-registered, from commit `bc3a8af`, with the frozen source hash for decoding and
scoring and no uncommitted changes (`provenance` in its `bench.json`). It ran under the current rule, with the main
run's plan: 200 utterances, 5 test reruns and no calibration reruns, both gate channels, base.en, so its decisions read
like the main bank's. v1's column is under the first rule, so only its error counts compare.

<!-- table: sealed_v2 -->
| held-out half of each bank | main bank (sign-flip-tarone) | sealed v1 (sd-M) | sealed v2 (sign-flip-tarone) |
| --- | --- | --- | --- |
| planted regressions blocked (PolicyEar / WER / CER / entity) | 5/7 / 4/7 / 3/7 / 6/7 | 7/7 / 4/7 / 4/7 / 6/7 | 4/7 / 3/7 / 3/7 / 5/7 |
| slot values wrong, gate channels | 129/428 | 94/390 | 102/378 |
| wrong on plain `g711` | 53/214 | 36/195 | 41/189 |
| silent, gate channels | 4/428 | 5/390 | 9/378 |
| silent on plain `g711` | 1/214 | 1/195 | 4/189 |
| extractor lost a value Whisper wrote (lower bound), gate channels | 13 (10%) | 4 (4%) | 5 (5%) |
| a doubled character collapsed, gate channels | 21 | 18 | 14 |
| unchanged test reruns blocked (PolicyEar / WER / CER / entity) | 0/5 / 1/5 / 1/5 / 0/5 | 4/5 / 0/5 / 0/5 / 0/5 | 0/5 / 0/5 / 0/5 / 0/5 |
| edge vs WER / CER / entity | 1 / 2 / 0 | 3 / 3 / 1 | 2 / 2 / 0 |
| success criteria met | 2 of 6 | 3 of 6 | 2 of 6 |
| failure criteria met | 0 of 4 | 1 of 4 | 0 of 4 |
<!-- /table: sealed_v2 -->

<!-- table: sealed_v2_gate -->
| case | kind | main bank (sign-flip-tarone): PolicyEar / WER / CER / entity | sealed v2 (sign-flip-tarone): same order | sealed v2: PolicyEar's K |
| --- | --- | --- | --- | --- |
| `no_resample` | regression | BLOCK / BLOCK / BLOCK / BLOCK | BLOCK / BLOCK / BLOCK / BLOCK | 9 |
| `vad_onset_clip` | regression | BLOCK / BLOCK / BLOCK / BLOCK | BLOCK / BLOCK / BLOCK / BLOCK | 8 |
| `lowpass_2500` | regression | BLOCK / BLOCK / BLOCK / BLOCK | pass / BLOCK / BLOCK / BLOCK | 3 |
| `beam_narrow` | regression | pass / pass / pass / pass | pass / pass / pass / pass | 1 |
| `no_vocab_prompt` | regression | pass / pass / pass / BLOCK | pass / pass / pass / pass | 2 |
| `repeated_digit_collapse` | regression | BLOCK / BLOCK / pass / BLOCK | BLOCK / pass / pass / BLOCK | 3 |
| `zip_int_cast` | regression | BLOCK / pass / pass / BLOCK | BLOCK / pass / pass / BLOCK | 1 |
| `vad_end_timeout_short` | lookalike | BLOCK / BLOCK / BLOCK / BLOCK | BLOCK / BLOCK / BLOCK / BLOCK | 6 |
| `vocab_prompt_extended` | lookalike | pass / pass / pass / pass | pass / pass / pass / pass | 1 |
| `discourse_filter` | lookalike | pass / BLOCK / BLOCK / BLOCK | pass / BLOCK / BLOCK / BLOCK | 1 |
| `numbers_as_words` | lookalike | pass / pass / pass / pass | pass / pass / pass / pass | 1 |
<!-- /table: sealed_v2_gate -->

- **False blocks.** PolicyEar blocked 0 of 5 unchanged test reruns, and WER, CER and entity 0 of 5 each. That is what
  the rule change was for. The reruns share a single base run, so they are not independent trials.
- **Regressions.** PolicyEar blocked 4 of 7 planted regressions, entity 5, WER and CER 3 each. PolicyEar missed
  `lowpass_2500` at K 3: slot errors rose from 102 to 118, spread over 6 slot types, and none of the metrics it could
  test reached p 0.0167 or below, while entity's pooled span rate blocked it. So did WER and CER. The same per-field
  trade-off as on the main bank. `beam_narrow` and `no_vocab_prompt` passed every gate.
- **Edge.** PolicyEar's edge is 2 over WER and 2 over CER, the two planted text bugs, and 0 over entity, which blocks
  both, as on the main bank. The edge counts only cases PolicyEar gets right and a baseline gets wrong; `lowpass_2500`
  goes the other way against WER, CER and entity alike. So the blind set doesn't make PolicyEar a stronger gate than
  entity, and its edge over WER and CER rests on bugs I planted.
- **Errors.** base.en got 102 of 378 slot values wrong on the gate channels (41 of 189 on plain G.711), 9 were silent
  (4 of 189 on plain G.711), and the extractor lost 5 values Whisper wrote (5%).
- **Criteria.** 2 of 6 success criteria met and 0 of 4 failure criteria, the same lines as on the main bank:

<!-- table: sealed_v2_criteria -->
| pre-registered criterion | status | from the bench |
| --- | --- | --- |
| success: PolicyEar blocks ≥ 6 of 7 regressions | not met | PolicyEar blocks 4 of 7: no_resample, vad_onset_clip, repeated_digit_collapse, zip_int_cast |
| success: PolicyEar blocks 0 of 5 unchanged reruns | **met** | PolicyEar passed all 5 unchanged reruns with a verdict |
| success: normalised WER misses ≥ 3 of the 6 non-sanity regressions | **met** | normalised WER misses (passes) 4 of 6: beam_narrow, no_vocab_prompt, repeated_digit_collapse, zip_int_cast |
| success: entity-weighted misses at least one regression PolicyEar blocks | not met | regressions PolicyEar blocks and entity passes: none |
| success: WER blocks vad_end_timeout_short and PolicyEar passes it | not met | vad_end_timeout_short: wer blocks, PolicyEar blocks |
| success: on G.711, ≥ 20% of MBI, DOB, deductible and carrier errors are silent | not met | base.en g711: 1 of 15 errors silent (7%; mbi 1/10, dob 0/4, deductible 0/1, carrier 0/0) |
| failure: entity-weighted ties on every regression and no measured look-alike splits the gates | not met | entity ties PolicyEar on 6 of 7 regressions; measured look-alikes where a baseline and PolicyEar differ: none |
| failure: some gate misses the no_resample sanity case | not met | no_resample passed by: no gate |
| failure: PolicyEar blocks an unchanged rerun at its own threshold | not met | PolicyEar passed all 5 unchanged reruns with a verdict |
| failure: base.en slot error rate on G.711 near zero (&lt; 2%) | not met | base.en g711: Whisper + extractor slot error rate 41/189 = 21.7% |
<!-- /table: sealed_v2_criteria -->

### Sealed set v1: the first rule (history)

v1 was scored under the first rule, per-metric thresholds from the spread of the base and 5 calibration reruns on the
bank's dev half, with the same plan as the main run then (200 utterances, 5 calibration and 5 test reruns, both gate
channels, base.en). Its decisions are not comparable with the main bank's below, which are under the current rule; its
error counts are.

<!-- table: sealed -->
| held-out half of each bank | main bank (sign-flip-tarone) | sealed v1 (sd-M) |
| --- | --- | --- |
| slot values wrong, gate channels | 129/428 | 94/390 |
| wrong on plain `g711` | 53/214 | 36/195 |
| silent, gate channels | 4/428 | 5/390 |
| silent on plain `g711` | 1/214 | 1/195 |
| extractor lost a value Whisper wrote (lower bound), gate channels | 13 (10%) | 4 (4%) |
| a doubled character collapsed, gate channels | 21 | 18 |
| unchanged test reruns blocked (PolicyEar / WER / CER / entity) | 0/5 / 1/5 / 1/5 / 0/5 | 4/5 / 0/5 / 0/5 / 0/5 |
| edge vs WER / CER / entity | 1 / 2 / 0 | 3 / 3 / 1 |
| success criteria met | 2 of 6 | 3 of 6 |
| failure criteria met | 0 of 4 | 1 of 4 |
<!-- /table: sealed -->

<!-- table: sealed_gate -->
| case | kind | main bank (sign-flip-tarone): PolicyEar / WER / CER / entity | sealed v1 (sd-M): same order |
| --- | --- | --- | --- |
| `no_resample` | regression | BLOCK / BLOCK / BLOCK / BLOCK | BLOCK / BLOCK / BLOCK / BLOCK |
| `vad_onset_clip` | regression | BLOCK / BLOCK / BLOCK / BLOCK | BLOCK / BLOCK / BLOCK / BLOCK |
| `lowpass_2500` | regression | BLOCK / BLOCK / BLOCK / BLOCK | BLOCK / BLOCK / BLOCK / BLOCK |
| `beam_narrow` | regression | pass / pass / pass / pass | BLOCK / pass / pass / pass |
| `no_vocab_prompt` | regression | pass / pass / pass / BLOCK | BLOCK / BLOCK / BLOCK / BLOCK |
| `repeated_digit_collapse` | regression | BLOCK / BLOCK / pass / BLOCK | BLOCK / pass / pass / BLOCK |
| `zip_int_cast` | regression | BLOCK / pass / pass / BLOCK | BLOCK / pass / pass / BLOCK |
| `vad_end_timeout_short` | lookalike | BLOCK / BLOCK / BLOCK / BLOCK | BLOCK / BLOCK / BLOCK / BLOCK |
| `vocab_prompt_extended` | lookalike | pass / pass / pass / pass | pass / pass / pass / pass |
| `discourse_filter` | lookalike | pass / BLOCK / BLOCK / BLOCK | pass / BLOCK / BLOCK / BLOCK |
| `numbers_as_words` | lookalike | pass / pass / pass / pass | pass / pass / pass / pass |
<!-- /table: sealed_gate -->

- **False blocks.** Under the first rule PolicyEar blocked 4 of 5 unchanged test reruns there (WER, CER and entity 0 of
  5). The base and its calibration reruns varied little there, so its thresholds came out tight: an MBI rise of 2.4
  errors blocked, and 3.7 for policy_number. Total slot errors on its test reruns (90 to 104) straddle the base's 94, so
  the blocks came from rises in single metrics past those thresholds. With so few draws a per-slot threshold is itself
  noisy. This is why I replaced the rule.
- **Regressions.** PolicyEar blocked all 7, including `beam_narrow`, which every baseline passed, but with unchanged
  reruns blocked too, those blocks show little.
- **Text bugs.** Both planted bugs passed WER and CER. The entity gate blocked both, so the edge over entity was 1.
- **Errors.** base.en got 94 of 390 slot values wrong (36 of 195 on plain G.711), 5 were silent, and the extractor
  lost 4 values Whisper wrote (4%): fewer wrong values than on the main bank, and silent errors still rare.
