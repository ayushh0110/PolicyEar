"""Which slot errors the extractor causes (scorer side; reads truth/).

For every wrong slot value (silent, detectable or missing) of a run, ask whether the true value is in the
transcript anyway, read by a deliberately simple reading that shares no code with extract.py. If it is, STT wrote
the value and the extractor lost it; otherwise the error counts as STT's. The simple reading misses forms the
extractor's rules are for ("5c as in Cat08", feet and inches), so the extractor's share is a lower bound.

The reading, per transcript: split into alphanumeric tokens; drop "as in Word" and "is in Word"; digit words and
"oh" become digits, NATO words and single letters become letters, numerals stay, upper-case letter runs and mixed
letter-digit tokens are kept as written, "double X" and "triple X" repeat the next token's first character; any
other word ends a run. A digit-type, amount or deductible value is found when it is a substring of one run (O read
as 0 on both sides); a DOB when MMDDYYYY, MMDDYY or MDYYYY is; a carrier when its name is in the text.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from policyear.dataset import read_truth, read_utterances
from policyear.extract import SUPPORTED_TYPES, extract_slots
from policyear.runs import read_run
from policyear.score import classify

DIGIT_WORDS = {"zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
               "six": "6", "seven": "7", "eight": "8", "nine": "9"}
NATO = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo", "lima",
        "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
        "xray", "yankee", "zulu")
NATO_LETTER = {word: word[0].upper() for word in NATO} | {"juliett": "J", "alfa": "A"}
REPEAT = {"double": 2, "triple": 3}


def reading_runs(text: str) -> list[str]:
    """The transcript as runs of characters an ID could be spelled with (see the module docstring)."""
    tokens = re.findall(r"[A-Za-z0-9]+", re.sub(r"(?i)x-ray", "xray", text))
    runs, current, repeat, i = [], "", 1, 0
    while i < len(tokens):
        token, low = tokens[i], tokens[i].lower()
        if low in ("as", "is") and i + 2 < len(tokens) and tokens[i + 1].lower() == "in":
            i += 3
            continue
        if low in REPEAT:
            repeat = REPEAT[low]
            i += 1
            continue
        if low in DIGIT_WORDS and not (low == "o" and token == "O"):
            chars = DIGIT_WORDS[low]
        elif low in NATO_LETTER:
            chars = NATO_LETTER[low]
        elif token.isdigit() or len(token) == 1 or token.isupper() or (any(c.isdigit() for c in token)):
            chars = token.upper()
        else:
            if current:
                runs.append(current)
            current, repeat, i = "", 1, i + 1
            continue
        current += chars[0] * (repeat - 1) + chars
        repeat = 1
        i += 1
    if current:
        runs.append(current)
    return runs


def _zero(value: str) -> str:
    return value.upper().replace("O", "0")


def value_in_transcript(slot_type: str, value: str, text: str) -> bool:
    """True when the simple reading finds the true value in the transcript."""
    if slot_type == "carrier":
        flat = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
        return " ".join(re.findall(r"[a-z0-9]+", value.lower())) in flat
    runs = [_zero(r) for r in reading_runs(text)]
    if slot_type == "dob":
        year, month, day = value.split("-")
        wanted = {month + day + year, month + day + year[2:], str(int(month)) + str(int(day)) + year}
    else:
        wanted = {_zero(value.replace(".", ""))}
    return any(w in r for w in wanted for r in runs)


def collapsed_double(truth: str, extracted: str | None) -> bool:
    """True when the extracted value is the truth with one character of a doubled pair removed."""
    if extracted is None or len(extracted) != len(truth) - 1:
        return False
    return any(truth[i] == truth[i + 1] and truth[:i] + truth[i + 1:] == extracted for i in range(len(truth) - 1))


def _tally(cell: dict[str, int], outcome: str, by_extractor: bool, collapsed: bool) -> None:
    cell["errors"] += 1
    cell["extractor"] += by_extractor
    cell["silent"] += outcome == "silent"
    cell["silent_extractor"] += outcome == "silent" and by_extractor
    cell["collapsed_double"] += collapsed


def error_causes(dataset: Path, run: Path, split: str, channels: Sequence[str]) -> dict:
    """Per channel: slot values, errors, how many the extractor caused (lower bound), the silent ones and their cause,
    and how many are a collapsed doubled character; overall and by slot type."""
    _, transcripts = read_run(run)
    utterances, truth = read_utterances(dataset), read_truth(dataset)
    fields = ("values", "errors", "extractor", "silent", "silent_extractor", "collapsed_double")
    out: dict[str, dict] = {}
    for (_, channel), (utt_id, text) in sorted(transcripts.items()):
        utt = utterances[utt_id]
        if channel not in channels or utt.split != split:
            continue
        cell = out.setdefault(channel, {"all": dict.fromkeys(fields, 0), "by_type": {}})
        values = extract_slots(text, utt.asked, utt.context)
        for slot in truth[utt_id].slots:
            if slot.type not in SUPPORTED_TYPES:
                continue
            got = values.get(slot.type)
            outcome = classify(slot.type, slot.value, got, utt.context)
            cell["all"]["values"] += 1
            cell["by_type"].setdefault(slot.type, dict.fromkeys(fields, 0))["values"] += 1
            if outcome == "correct":
                continue
            found = value_in_transcript(slot.type, slot.value, text)
            collapsed = collapsed_double(slot.value, got)
            _tally(cell["all"], outcome, found, collapsed)
            _tally(cell["by_type"].setdefault(slot.type, dict.fromkeys(fields, 0)), outcome, found, collapsed)
    return {ch: out[ch] for ch in channels if ch in out}
