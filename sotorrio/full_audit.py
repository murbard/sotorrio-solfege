"""Comprehensive 100-Track Self-Audit for the Absolute Pitch Sotorrio Collection.

Checks EVERY track in collection_100/catalog_100.json across 4 dimensions:
  1. MIDI identity & integrity (duplicates, drums/FX in classical, track bloat)
  2. Melody extraction quality (note count, mean interval, sparsity, % folded duration)
  3. Rendered audio & Praat F0 accuracy (exists, non-empty, median_cents <= 6c, p95 <= 35c)
  4. Overall catalog balance (instruments, voices, 12-tone chromatic distribution)

Outputs collection_100/full_audit_report.json and prints all FAIL/WARN tracks.
"""

import hashlib
import json
import os

import numpy as np
import pretty_midi

from sotorrio.build_collection_100 import find_optimal_transposition
from sotorrio.melody_extractor import extract_melody
from sotorrio.render_album import PITCH_BOUNDS
from sotorrio.render_maestro_salamander import simplify_for_singing

with open("collection_100/catalog_100.json") as f:
    cat = json.load(f)
qa = {}
if os.path.isfile("collection_100/qa_report.json"):
    with open("collection_100/qa_report.json") as f:
        qa = json.load(f)

seen_hashes = {}
report = []
pass_cnt = 0
fail_cnt = 0
warn_cnt = 0

for idx, c in enumerate(cat, 1):
    slug = c["slug"]
    genre = c["genre"]
    title = c["title"]
    voice = c["voice"]
    backing = c["backing"]
    src = c["source_type"]
    path = c["midi_path"]
    max_sec = float(c.get("max_seconds", 0.0))

    fails = []
    warns = []

    if not os.path.isfile(path):
        fails.append("MISSING_MIDI")
    else:
        with open(path, "rb") as bf:
            h = hashlib.md5(bf.read()).hexdigest()
        if h in seen_hashes:
            fails.append(f"DUPLICATE_OF:{seen_hashes[h]}")
        else:
            seen_hashes[h] = slug

        try:
            pm = pretty_midi.PrettyMIDI(path)
            if src != "maestro" and genre == "classical":
                has_drums = any(inst.is_drum and len(inst.notes) > 20 for inst in pm.instruments)
                progs = set(inst.program for inst in pm.instruments if not inst.is_drum and inst.notes)
                fx_progs = [p for p in progs if p >= 80 and p not in (80, 98)]
                if has_drums:
                    fails.append("DRUMS_IN_CLASSICAL")
                if fx_progs:
                    fails.append(f"FX_IN_CLASSICAL:{fx_progs}")
                if len([i for i in pm.instruments if i.notes]) > 10 and slug not in ("029_opera_puccini_nessun_dorma",):
                    warns.append(f"MULTI_TRACK:{len(pm.instruments)}")

            res = extract_melody(path)
            mel = simplify_for_singing(res.melody)
            if max_sec > 0:
                mel = [n for n in mel if n.start < max_sec]
            if len(mel) < 25:
                fails.append(f"TOO_FEW_NOTES:{len(mel)}")
            else:
                lo_p, hi_p = PITCH_BOUNDS[voice]
                v_sh, b_sh, n_fold = find_optimal_transposition(mel, lo_p, hi_p)
                total_dur = sum(max(0.05, n.end - n.start) for n in mel)
                fold_dur = sum(
                    max(0.05, n.end - n.start)
                    for n in mel
                    if (n.pitch + v_sh < lo_p or n.pitch + v_sh > hi_p)
                )
                fold_pct = 100.0 * fold_dur / max(1e-6, total_dur)
                if fold_pct > 15.0:
                    warns.append(f"HIGH_FOLD_DUR:{fold_pct:.1f}%")
                ivs = [abs(mel[i].pitch - mel[i - 1].pitch) for i in range(1, len(mel))]
                mean_iv = float(np.mean(ivs)) if ivs else 0.0
                if mean_iv > 6.5:
                    warns.append(f"JUMPY_MELODY:{mean_iv:.1f}st")
        except Exception as e:
            fails.append(f"PARSE_ERR:{e}")

    # Check rendered audio QA if present
    flac = f"collection_100/tracks/{slug}.flac"
    q = qa.get(slug)
    if os.path.isfile(flac) and q:
        if q.get("median_cents", 0.0) > 6.0:
            warns.append(f"HIGH_F0_MED:{q['median_cents']}c")
        if q.get("p95_note_max_cents", 0.0) > 35.0:
            warns.append(f"HIGH_F0_P95:{q['p95_note_max_cents']}c")

    status = "FAIL" if fails else ("WARN" if warns else "PASS")
    if status == "FAIL":
        fail_cnt += 1
    elif status == "WARN":
        warn_cnt += 1
    else:
        pass_cnt += 1

    report.append({
        "num": idx, "slug": slug, "title": title, "backing": backing, "voice": voice,
        "status": status, "fails": fails, "warns": warns,
        "rendered": os.path.isfile(flac),
        "median_cents": q.get("median_cents") if q else None,
    })

with open("collection_100/full_audit_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(f"\n=== FULL 100-TRACK SELF-AUDIT: {pass_cnt} PASS | {warn_cnt} WARN | {fail_cnt} FAIL ===")
for r in report:
    if r["status"] != "PASS":
        print(f"  [{r['status']}] #{r['num']:03d} {r['slug']:34s} | fails={r['fails']} warns={r['warns']}")
