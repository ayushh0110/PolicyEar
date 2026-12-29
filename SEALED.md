# Sealed sets: hashes, writers, pre-registration and results

The README's blind numbers come from two sealed banks of caller-turn templates. This file records what I fixed before
each run and how each run went, so the claims can be checked against something committed. The banks themselves stay
outside this repository; only their sha256 values are here.

Commit ids below are from the development repository this folder was cut from. Each run's `bench.json` records the
commit and source hash it decoded and scored from, under `provenance`.

## The two banks

| bank | file (outside this repo) | sha256 | written | templates |
| --- | --- | --- | --- | --- |
| v1 | `infer-policyear-sealed-v1.json` | `89f8680068a85c3a404277b42f4d8fac693b7fb85ebf7a0e23ee43b81af31245` | Dec 25, 2026 | 56, 14 per flow |
| v2 | `infer-policyear-sealed-v2.json` | `47ba11794694b9d2f9b7106187f5c38176ffa85577b37a151b8dd42fd7d6385f` | Dec 26, 2026 | 64, 16 per flow |

Each hash was committed before the run that scored its bank (v1 on Dec 25, v2 on Dec 26 at 12:36 UTC, hours before the
v2 run). `policyear generate` and `policyear bench` take `--expect-sha256 HEX` and refuse the file, writing nothing,
when its hash differs.

### Who wrote them, and how

I did not write either bank, and I have not seen the wording of either. Each was written in its own separate session,
apart from the one that built this code. That session read only:

- the template schema (`src/policyear/templates.py`), `src/policyear/sealed.py` and the slot names in
  `src/policyear/slots.py`;
- the list of discourse words in `src/policyear/postproc.py` (so no slot segment holds one);
- the written dataset design: how many utterances, flows and slot types a bank must yield, and the sealed-wording
  rules;
- for v2 only, this record of v1, for the format and the process.

It did not open the first bank's templates (`src/policyear/data/templates.json`), the script that builds them, any
extractor or checker module (`normalize`, `extract`, `validators`, `catalogue`) or their tests, and saw no labels or
results. The v2 writer also did not open the v1 bank, anything under `measure*/`, or any review of this code. So each
bank is its writer's own wording, not a rewording of an earlier one: ids, placeholders and segment kinds do not mirror
the first bank. Since neither writer saw the earlier wordings, neither checked for four-word runs shared with them.

Both writers checked their file before handing over its hash: `load_bank` accepts it; ids are unique and carry their
own prefix (`sealed-`, `sealed2-`); closers and other non-slot segments hold no numerals or digit words (v1 allows the
fixed "have a good one"); no discourse word sits inside a slot segment; and `policyear generate --templates FILE
--expect-sha256 HEX` builds 200 utterances on seeds 0 to 5 with the required mix (a 100 / 100 dev and held-out split,
every flow at least 30, every slot type at least 40 overall and at least 16 per split for v1, 19 for v2, discourse
words outside slots in more than half the utterances), and refuses the file under a wrong hash. The v2 writer deleted
the generated outputs after the check.

Each bank splits into dev and held-out by the hash of its own template ids (held-out per flow, quote intake, policy
change, Medicare intake, billing payment: v1 8, 4, 5, 6; v2 9, 10, 9, 9).

## The rule both runs followed

Nobody opens a sealed file before it is scored. It is scored exactly once, on the reference engines, after the code
is frozen, with `policyear bench --backend reference --templates FILE --expect-sha256 HEX`. The seeds and every other
argument are written here and committed before the run. The result goes in the README beside the main bank's, whatever
it is. A crash before `bench.json` is written may be fixed (outside the extractor, scoring and gate, recorded here with
the new hash) and the same command run again on the same `--out`, which resumes from finished clips; that is not a
second scoring. No other run on the file.

Only `bench.json` and the log of each run are committed. The sealed datasets, audio and transcripts stay untracked
(`.gitignore`), so the sealed wording never enters this repository.

## v1: the first gate rule

Pre-registered on Dec 26, 2026 at 03:53 UTC, just before the run, in commits `e96bbe5` and `78bf321`. Code: that commit, `src_sha256`
`acb99e11fcadaf5591d5f211d0a8b36ff324e11aaf56735c690e46b5d6c3daf4` (every `.py` and `.json` file under
`src/policyear`, as `bench.code_version()` computes it). Command, run from this directory, as written then except that
the folder outside the repository that holds the sealed files is shown as `$SEALED_DIR`:

    nohup .venv-reference/bin/python -m policyear bench \
        --backend reference \
        --utts 200 \
        --reruns 5 \
        --channels g711_snr10,g711_loss2 \
        --seed 0 \
        --stt-model base.en \
        --workers 4 \
        --templates $SEALED_DIR/infer-policyear-sealed-v1.json \
        --expect-sha256 89f8680068a85c3a404277b42f4d8fac693b7fb85ebf7a0e23ee43b81af31245 \
        --out measure-sealed \
        > measure-sealed.log 2>&1 &

This is the main run's call (`python -m policyear.measure --full` runs `run_bench("reference", out, utts=200,
reruns=5, channels=("g711_snr10", "g711_loss2"), workers=4, stt_model="base.en", sweep=True)` at dataset seed 0).
Fixed by it: renders at rate 1.0 with the voices `af_heart` and `am_michael` alternating within each split; base seed
0; calibration reruns on dev at seeds 1 to 5; test reruns on held-out at seeds 6 to 10; the planted cases; the first
rule, sd-M (a threshold per metric from the spread of the six dev draws, alpha 0.05, M PolicyEar 9, WER 1, CER 1,
entity 2); entity weight 3; the silent-error sweep. Machine: a 4-core sandbox, offline, weights cached.

Result: ran once from `78bf321`, no crash, no resume, no rerun; 2,686 s, 4,399 STT decodes. Output:
`measure-sealed/bench.json` (sha256 `cf5b7d34580301806f4fb49128e9dacfb7b90ee366982bda4b4ebf2c508e23dd`) and
`measure-sealed/run.log`. PolicyEar blocked every planted regression but also 4 of 5 unchanged test reruns, so its
blocks said little; WER, CER and entity blocked no unchanged rerun. Six dev draws made the per-slot thresholds too
noisy to carry over to another bank. That is why the rule was replaced. The README's "Sealed set v1" section has the
tables.

## v2: the current gate rule

Pre-registered on Dec 26, 2026 at 16:00 UTC, before the run. The current rule (sign-flip-tarone) was built in commit
`43197c5`. At that commit and when the plan was written, `src_sha256` was
`2d025b4b178e02139ec97f9574f52c855b56010efa9821392fb4074d480546e9`. The plan allowed only the README checker
(`readme_check.py`, `readme_claims.py`, which no benchmark number reads) to change before the run, and fixed the hash
over every other file under `src/policyear` (42 files) at `8e2eb82fe24b87f57fcc2be1aa19d81e152c018bcc9bdb623696b34ba15cf3d9`.

Command, from this directory (`$SEALED_DIR` as above):

    nohup .venv-reference/bin/python -m policyear bench \
        --backend reference \
        --utts 200 \
        --reruns 5 \
        --channels g711_snr10,g711_loss2 \
        --seed 0 \
        --stt-model base.en \
        --workers 4 \
        --templates $SEALED_DIR/infer-policyear-sealed-v2.json \
        --expect-sha256 47ba11794694b9d2f9b7106187f5c38176ffa85577b37a151b8dd42fd7d6385f \
        --out measure-sealed-v2 \
        > measure-sealed-v2.log 2>&1 &

Fixed by it: 200 utterances (100 held-out) at dataset seed 0; renders at rate 1.0, the two voices alternating within
each split; the base run at seed 0 on both splits; 5 unchanged test reruns on held-out at seeds 6 to 10; no
calibration reruns (the current gate needs none); the eleven cases on held-out (seven regressions, two measured
look-alikes, two by design); entity weight 3; the silent-error sweep; 20 bootstrap resamples for the stability figure.

The gate rule, for every gate (`threshold_rule` in `bench.json`): sign-flip-tarone, alpha 0.05, M as the bound on
Tarone's K (PolicyEar 9, WER 1, CER 1, entity 2), unit the utterance (both gate channels of a clip pooled), room to
get worse counted from either run. A metric is blind under 10 observations or under 5 utterances with room to rise. K
is the smallest number from 1 to M such that at most K of the gate's non-blind metrics can reach 0.05 / K; those block
at an exact one-sided paired sign-flip p of 0.05 / K or less, the rest cannot block, and a gate blocks when any metric
blocks. Every slot type blind means no verdict.

How the result would be read, fixed before the run: every number is the bench's own, on the v2 bank's held-out half,
reported beside the main bank's and v1's whatever it is: the gate table with each gate's K, the unchanged reruns
blocked per gate, the edges, and the ten pre-registered criteria with the status `bench.json` gives them. The five
reruns share one base run, so "k of 5" is not five independent trials. A block, or no block, is reported as it is and
is not a reason to change the rule, M, alpha or the criteria afterwards.

Result: ran once from commit `bc3a8af`, with `src_sha256` `2d025b4b...` and `src_dirty` false for both decoding and
scoring, the frozen hash. No crash, no resume, no rerun. Started about 16:23 UTC, `bench.json` written 17:03 UTC
(2,382 s, 3,399 STT decodes). Output: `measure-sealed-v2/bench.json` (sha256
`305767e6e2e5be43f29306d3ac130262d31fa744850f58ab713678facfcc36c7`) and `measure-sealed-v2/run.log`. PolicyEar
blocked 4 of 7 planted regressions and 0 of 5 unchanged reruns; entity blocked 5 of 7 and 0 of 5. The README's Results
and "Sealed set v2" sections give the full reading; `make check-readme` checks every number there against this
`bench.json`.

## Changes to the code after the v2 run

None of these rescored or rewrote any `bench.json`.

- The README rewrite for the current rule changed only `readme_check.py` and `readme_claims.py`. It was edited in a
  scratch copy while the run went and copied into `src` only after `bench.json` was written. At commit `95cc055`,
  `src_sha256` was `18a1c5c7139046a77202629ed16679ca11b29062320b8f15a9cb155ee2156902`; the 42-file hash was still
  `8e2eb82f...`.
- Filling in the v2 numbers changed the same two files again. At commit `c0c8eb7`, `src_sha256` was
  `224442fbbf8dbd43029f2ea2adfbf8bf257ee4d5f2a28cf85c1dbdf0ebd877f0`; the 42-file hash was still `8e2eb82f...`.
- A last tidy-up, for publishing, changed comments and docstrings in other files under `src/policyear` (so the 42-file
  hash is no longer `8e2eb82f...`) and one printed heading (`policyear table` now says "pre-registered criteria"). It
  changed no code path a number reads: the package tests pass, and `make reproduce` rescores the shipped main-bank
  transcripts and requires every number to equal `measure/bench.json`.

One slip, for the record: during the README rewrite, after the v2 run had ended and its `bench.json` was written, one
v2 criterion line (base.en slot error rate on G.711, 41 of 189) was seen before the v2 numbers were filled in. The run,
the bench and every decision in it were already fixed, so it changes nothing.

To recompute the 42-file hash from this directory:

    .venv/bin/python -c "import hashlib; from pathlib import Path; s = Path('src/policyear'); d = hashlib.sha256(); [d.update(p.relative_to(s).as_posix().encode() + b'\0' + p.read_bytes() + b'\0') for p in sorted(x for x in s.rglob('*') if x.is_file() and x.suffix in ('.py', '.json') and '__pycache__' not in x.parts and x.name not in ('readme_check.py', 'readme_claims.py'))]; print(d.hexdigest())"
