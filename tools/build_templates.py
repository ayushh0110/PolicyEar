import json, sys
O, S, F, C = "opener", "slot", "filler", "closer"
def t(flow, n, ctx, *segs):
    asked = []
    for kind, text in segs:
        if kind == S:
            import re
            ph = re.findall(r"\{([a-z_]+)\}", text)
            assert len(ph) == 1, text
            asked.append(ph[0])
    return {"id": f"{flow}-{n:02d}", "flow": flow, "asked": asked, "context_keys": ctx,
            "segments": [{"kind": k, "text": x} for k, x in segs]}

QI, PC, MI, BP = "quote_intake", "policy_change", "medicare_intake", "billing_payment"
st, stc = ["state"], ["state", "carrier"]
T = [
# ---------------- quote intake: vin, zip, dob, carrier, deductible ----------------
t(QI, 1, st, (O, "okay so"), (S, "the VIN is {vin}"), (F, "um, and right now"),
  (S, "I'm with {carrier}"), (S, "and I'd want the deductible at {deductible}"), (C, "that's what I have now, so whatever's cheaper")),
t(QI, 2, st, (O, "yeah, um"), (S, "currently it's {carrier}"), (F, "and for the deductible, I guess"),
  (S, "{deductible}"), (C, "thanks so much, have a good one")),
t(QI, 3, st, (O, "sure"), (S, "my date of birth is {dob}"), (F, "uh, my current insurance is"),
  (S, "{carrier}"), (F, "and, I mean, I'd keep the deductible the same, so"), (S, "{deductible}"),
  (C, "if you can beat my rate that'd be great")),
t(QI, 4, st, (O, "well"), (S, "the car's parked at home, ZIP code {zip}"), (F, "um, insurance-wise I'm with"),
  (S, "{carrier}"), (S, "and the deductible should be {deductible}"), (C, "is that enough to get a quote")),
t(QI, 5, st, (O, "okay, um, let me think"), (S, "I'd say a deductible of {deductible}"), (F, "and like, who I have now is"),
  (S, "{carrier}"), (C, "they just raised my rate so I'm shopping around")),
t(QI, 6, st, (O, "yeah so"), (S, "I've been with {carrier}"), (F, "for, like, years, and"),
  (S, "the deductible is {deductible}"), (F, "and, uh, hang on, the VIN, I've got it on my phone, it's"),
  (S, "{vin}"), (C, "sorry, that took a minute")),
t(QI, 7, st, (O, "hi, yeah"), (S, "the VIN should be {vin}"), (F, "and, um, it stays overnight at my place, so the ZIP is"),
  (S, "{zip}"), (S, "and I currently have {carrier}"), (C, "okay, what else do you need")),
t(QI, 8, st, (O, "uh, sure"), (S, "these days I'm insured through {carrier}"), (S, "my birthday is {dob}"),
  (F, "and the deductible, um, I'd want to go with"), (S, "{deductible}"), (C, "great, thank you")),
t(QI, 9, st, (O, "alright"), (S, "I think {deductible} for the deductible"), (F, "and, uh, wait, that's the mailing address, the car's actually kept at my mom's, so the ZIP there is"),
  (S, "{zip}"), (C, "she lives pretty close by")),
t(QI, 10, st, (O, "okay so, um"), (S, "my current carrier is {carrier}"), (F, "and, you know, the car's garaged at"),
  (S, "ZIP {zip}"), (S, "deductible, let's do {deductible}"), (C, "and that's about it")),
t(QI, 11, st, (O, "yep"), (S, "the vehicle identification number is {vin}"), (F, "um, and I'd like"),
  (S, "the deductible at {deductible}"), (C, "if it doesn't make the premium crazy")),
t(QI, 12, st, (O, "oh, um, yeah"), (S, "I have {carrier}"), (C, "but honestly I'm not happy with them")),
t(QI, 13, st, (O, "well, let me see"), (S, "deductible would be {deductible}"), (F, "and my, uh, date of birth"),
  (S, "it's {dob}"), (F, "and I'm with, um"), (S, "{carrier}"), (C, "right now, yeah, that's all of it")),
t(QI, 14, st, (O, "okay"), (S, "it's kept in ZIP code {zip}"), (F, "and, um, I was born"),
  (S, "{dob}"), (F, "and currently, like, I'm insured with"), (S, "{carrier}"), (C, "thanks for checking for me")),
t(QI, 15, st, (O, "um, okay"), (F, "the VIN, it's on the windshield, hold on"), (S, "{vin}"),
  (F, "and, uh, my date of birth"), (S, "is {dob}"), (S, "and a deductible of {deductible} is fine"), (C, "I just want the basics")),
t(QI, 16, st, (O, "yeah"), (S, "my insurance now is through {carrier}"), (F, "and, well, the car I need covered, the VIN is"),
  (S, "{vin}"), (C, "it's a used car I'm buying this weekend")),
# ---------------- policy change: policy_number, vin, zip (carrier in context) ----------------
t(PC, 1, stc, (O, "yeah, hi"), (F, "my policy number, let me grab it"), (S, "{policy_number}"),
  (F, "and I'm adding, um, a car I just bought, the VIN is"), (S, "{vin}"), (C, "I picked it up yesterday")),
t(PC, 2, stc, (O, "okay so"), (S, "the policy number is {policy_number}"), (F, "and, um, I moved, so the new ZIP code is"),
  (S, "{zip}"), (C, "same city, just a different neighborhood")),
t(PC, 3, stc, (O, "sure, um"), (S, "the VIN on the new truck is {vin}"), (C, "and I'm trading in the old car, so take that off please")),
t(PC, 4, stc, (O, "well"), (S, "my policy is {policy_number}"), (F, "and I'm swapping vehicles, so the, uh, new VIN"),
  (S, "it's {vin}"), (F, "and, you know, it'll be parked at my new place, ZIP"), (S, "{zip}"),
  (C, "can you make that start today")),
t(PC, 5, stc, (O, "yeah, um"), (S, "I moved to {zip}"), (F, "and, uh, it's for the, like, the Honda, the VIN is"),
  (S, "{vin}"), (C, "the other car stays where it is")),
t(PC, 6, stc, (O, "hi, okay"), (F, "hang on, it's on my card here, um"), (S, "it should be {policy_number}"),
  (C, "I'm calling because I need to make a change")),
t(PC, 7, stc, (O, "okay, so"), (S, "VIN is {vin}"), (F, "and, uh, the policy I want it on"),
  (S, "that's {policy_number}"), (C, "I think that's my auto policy, I have homeowners with you too")),
t(PC, 8, stc, (O, "um, yeah"), (S, "policy number {policy_number}"), (F, "and, I mean, we moved last month, so"),
  (S, "the garaging ZIP is now {zip}"), (F, "and the car we're adding, uh, the VIN is"), (S, "{vin}"),
  (C, "sorry, I know that's a lot")),
t(PC, 9, stc, (O, "well, um"), (S, "the new ZIP is {zip}"), (C, "I just updated my address and wanted the car updated too")),
t(PC, 10, stc, (O, "yeah so"), (S, "my policy number's {policy_number}"), (F, "and, like, I'm replacing my car, the VIN, let me read it off the paperwork"),
  (S, "{vin}"), (C, "did I read that right")),
t(PC, 11, stc, (O, "okay"), (S, "the VIN, it's {vin}"), (F, "and, um, it's going to be kept at my work now, which is"),
  (S, "ZIP code {zip}"), (C, "I park in the garage there overnight")),
t(PC, 12, stc, (O, "alright, um"), (F, "I'm looking at my declarations page, and"), (S, "it says {policy_number}"),
  (F, "and, uh, the new ZIP, we just moved, it's"), (S, "{zip}"), (C, "do I need to send anything else")),
t(PC, 13, stc, (O, "sure"), (S, "the vehicle I'm adding has VIN {vin}"), (F, "and, um, like, it'll be at"),
  (S, "{zip}"), (F, "and you probably need my policy number, so, uh"), (S, "{policy_number}"),
  (C, "thanks for your help with this")),
t(PC, 14, stc, (O, "yeah, um, okay"), (S, "my policy number is {policy_number}"), (F, "and the new car, the VIN should be"),
  (S, "{vin}"), (C, "let me know when it's added")),
t(PC, 15, stc, (O, "okay, um, hi"), (S, "policy number is {policy_number}"), (F, "and I sold my old car and got a new one, uh, the VIN"),
  (S, "it's {vin}"), (F, "and, like, it's parked at"), (S, "ZIP {zip}"), (C, "same as before, nothing changed there")),
t(PC, 16, stc, (O, "well, yeah"), (S, "the VIN of the car I'm adding is {vin}"), (F, "um, and my policy, let me look, it's"),
  (S, "{policy_number}"), (C, "my son's going to be driving it")),
# ---------------- medicare intake: mbi, dob, zip ----------------
t(MI, 1, st, (O, "okay, um"), (F, "let me get my card out, okay, my Medicare number is"), (S, "{mbi}"),
  (F, "and, uh, my birthday is"), (S, "{dob}"), (C, "is there anything else you need from me")),
t(MI, 2, st, (O, "well"), (S, "I was born {dob}"), (F, "and the, um, the Medicare number, hold on, I need my glasses"),
  (S, "it's {mbi}"), (C, "I hope I read that right")),
t(MI, 3, st, (O, "yes"), (S, "the number on my red, white and blue card is {mbi}"), (C, "is that the number you wanted")),
t(MI, 4, st, (O, "okay so"), (S, "Medicare number {mbi}"), (F, "um, date of birth"), (S, "{dob}"),
  (F, "and, uh, I live in"), (S, "ZIP code {zip}"), (C, "my daughter usually helps me with this stuff")),
t(MI, 5, st, (O, "yeah, um"), (S, "my ZIP is {zip}"), (F, "and, like, the Medicare ID, it's kind of long, it's"),
  (S, "{mbi}"), (C, "thank you, dear")),
t(MI, 6, st, (O, "alright"), (S, "my date of birth is {dob}"), (F, "and I'm at, um"), (S, "{zip}"),
  (F, "and you wanted the Medicare number too, right, okay, it's"), (S, "{mbi}"), (C, "that's everything on the card")),
t(MI, 7, st, (O, "uh, sure"), (S, "the Medicare number should be {mbi}"), (F, "and, you know, I'm in"),
  (S, "ZIP {zip}"), (C, "I just moved here in the spring")),
t(MI, 8, st, (O, "well, um"), (S, "my birthday's {dob}"), (C, "I am new to Medicare, so bear with me")),
t(MI, 9, st, (O, "okay, hang on"), (S, "the number on the card is {mbi}"), (F, "and, um, I was born on"),
  (S, "{dob}"), (C, "that should do it")),
t(MI, 10, st, (O, "yes, um"), (S, "I live in ZIP code {zip}"), (F, "and my, uh, date of birth is"),
  (S, "{dob}"), (F, "and, well, the Medicare number, I have it written down, it's"), (S, "{mbi}"),
  (C, "okay, what happens next")),
t(MI, 11, st, (O, "yeah so"), (S, "it's {mbi}"), (F, "um, and the ZIP"), (S, "that's {zip}"),
  (F, "and, like, my birthday, it's"), (S, "{dob}"), (C, "thanks for being patient with me")),
t(MI, 12, st, (O, "okay"), (S, "date of birth, {dob}"), (F, "and, um, my Medicare ID, let me see"),
  (S, "{mbi}"), (C, "my husband's on a different plan, just so you know")),
t(MI, 13, st, (O, "alright, um"), (F, "I have the card right here, so"), (S, "it says {mbi}"),
  (C, "I'm looking at it right now")),
t(MI, 14, st, (O, "uh, okay"), (S, "my Medicare number is {mbi}"), (F, "and I was, um, born"),
  (S, "{dob}"), (F, "and the ZIP code, uh, it's"), (S, "{zip}"), (C, "can you transfer me to the agent now")),
t(MI, 15, st, (O, "okay, yes"), (S, "I was born {dob}"), (F, "and, um, my Medicare number, the card's in my purse, here it is"),
  (S, "{mbi}"), (F, "and, uh, the ZIP"), (S, "should be {zip}"), (C, "I'm calling about the plans in my area")),
t(MI, 16, st, (O, "um, alright"), (S, "the Medicare number is {mbi}"), (F, "and, well, my birthday"),
  (S, "that's {dob}"), (C, "thank you for your patience")),
# ---------------- billing payment: policy_number, amount (carrier in context) ----------------
t(BP, 1, stc, (O, "yeah, hi"), (S, "my policy number is {policy_number}"), (F, "and I want to, um, pay"),
  (S, "{amount}"), (C, "that's the full balance I think")),
t(BP, 2, stc, (O, "okay so"), (S, "I want to make a payment of {amount}"), (F, "and, uh, the policy number, let me find it"),
  (S, "{policy_number}"), (C, "can you send me a receipt by email")),
t(BP, 3, stc, (O, "um, yeah"), (S, "I can pay {amount} today"), (C, "and then the rest next week if that's okay")),
t(BP, 4, stc, (O, "well"), (S, "the policy is {policy_number}"), (F, "and, um, the bill says I owe"),
  (S, "{amount}"), (C, "so I'd like to take care of that")),
t(BP, 5, stc, (O, "sure"), (F, "it's on the bill here, um"), (S, "policy number {policy_number}"),
  (C, "I got a past due notice and wanted to sort it out")),
t(BP, 6, stc, (O, "yeah so"), (S, "I want to put {amount} on it"), (F, "and, like, that's for policy"),
  (S, "{policy_number}"), (C, "same card as last time please")),
t(BP, 7, stc, (O, "okay, um"), (S, "it should be {policy_number}"), (F, "and, I mean, I'd like to pay"),
  (S, "the amount of {amount}"), (C, "and please don't cancel anything, I'm paying now")),
t(BP, 8, stc, (O, "alright"), (S, "I'll pay {amount}"), (C, "that's what the app said I owe")),
t(BP, 9, stc, (O, "hi, yeah"), (F, "hold on, let me pull up the email, okay, the policy number is"), (S, "{policy_number}"),
  (F, "and, uh, I want to pay"), (S, "{amount}"), (C, "thank you so much")),
t(BP, 10, stc, (O, "uh, okay"), (S, "the payment is {amount}"), (F, "and, you know, the policy"),
  (S, "it's {policy_number}"), (C, "I think autopay failed last month")),
t(BP, 11, stc, (O, "yeah, um, okay"), (S, "policy {policy_number}"), (F, "and, um, I'd like to pay, uh"),
  (S, "{amount}"), (C, "whatever the minimum due is, I think that's it")),
t(BP, 12, stc, (O, "well, um"), (S, "I'm only looking to pay {amount}"), (C, "I don't want my coverage to lapse")),
t(BP, 13, stc, (O, "okay"), (S, "the policy number's {policy_number}"), (F, "and, like, the total due is"),
  (S, "{amount}"), (C, "can I do that over the phone")),
t(BP, 14, stc, (O, "sure, um"), (S, "I'm paying {amount}"), (F, "and, uh, my policy number is"),
  (S, "{policy_number}"), (C, "and that's all I needed today")),
t(BP, 15, stc, (O, "yeah, hi, um"), (S, "it's {policy_number}"), (F, "and, uh, I'd like to pay"),
  (S, "{amount}"), (C, "and can you tell me when the next bill is due")),
t(BP, 16, stc, (O, "okay, so"), (S, "I owe {amount}"), (F, "and, um, my policy number, I have it right here"),
  (S, "{policy_number}"), (C, "I'd like to pay it all now")),
]
doc = {"source": {
  "written_by": "template-writer session (separate from builder; did not read extractor or normaliser code)",
  "date": "2026-12-25",
  "notes": ("First wording of the caller-turn bank, 16 templates per flow (quote intake, policy change, Medicare intake, "
            "billing payment). Written from the spec's Dataset design and Package layout sections, the template schema in "
            "templates.py, the structural requirements in test_dataset.py and test_isolation.py, ledger rows L14 and L38, and "
            "the SLOT_TYPES names in slots.py. normalize.py, extract.py, validators.py, catalogue.py, test_extract.py and "
            "test_normalize.py were not opened. Wording aims at ordinary US insurance callers; it was not tuned to be easy "
            "or hard to parse. Slot segments carry at most a short plain lead-in before the placeholder; hesitations, "
            "fillers and discourse words sit in opener and filler segments. Closers hold no numerals and no digit words, "
            "and the only 'one' in a closer is 'have a good one'. Each slot type appears at most once per template, and "
            "the asked list follows the order of the slot segments. The flow-specific slots (carrier and deductible in quote "
            "intake, mbi in Medicare intake, amount in billing payment) appear in most of their flow's templates, so the "
            "n = 200 per-type minimums are reachable. Context keys: state for quote and Medicare intake, state and carrier "
            "for policy change and billing payment.")},
  "templates": T}
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump(doc, fh, indent=1, ensure_ascii=False); fh.write("\n")
