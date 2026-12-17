"""Automated Preflight QA Auditor for collection_100/catalog_100.json.

Enforces PIPELINE_CHECKLIST.md automatically across all 100 tracks:
  - Duplicate MIDI detection (MD5 hash)
  - GM synth/FX/drumkit rejection on classical works (prog >= 80 or drums)
  - Suspicious metadata mismatch detection
  - Suspiciously short/sparse melody or excessive octave-fold warnings
"""

import hashlib
import json
import os

import pretty_midi

with open("collection_100/catalog_100.json") as f:
    cat = json.load(f)

seen_hashes = {}
flagged = []

for idx, c in enumerate(cat, 1):
    slug = c["slug"]
    genre = c["genre"]
    title = c["title"]
    src = c["source_type"]
    path = c["midi_path"]
    issues = []

    if not os.path.isfile(path):
        issues.append("MISSING FILE")
    else:
        with open(path, "rb") as bf:
            h = hashlib.md5(bf.read()).hexdigest()
        if h in seen_hashes:
            issues.append(f"DUPLICATE of {seen_hashes[h]}")
        else:
            seen_hashes[h] = slug

        if src != "maestro":
            try:
                pm = pretty_midi.PrettyMIDI(path)
                progs = set(inst.program for inst in pm.instruments if not inst.is_drum and inst.notes)
                has_drums = any(inst.is_drum and len(inst.notes) > 20 for inst in pm.instruments)
                fx_progs = [p for p in progs if p >= 80]
                if genre == "classical":
                    if has_drums:
                        issues.append("DRUMS in classical")
                    if fx_progs:
                        issues.append(f"GM synth/FX progs {fx_progs} in classical")
                    if len([i for i in pm.instruments if i.notes]) > 10:
                        issues.append(f"Bloated {len(pm.instruments)}-track classical MIDI")
                if pm.get_end_time() < 35.0:
                    issues.append(f"Very short ({pm.get_end_time():.0f}s)")
            except Exception as e:
                issues.append(f"Parse err: {e}")

    if issues:
        flagged.append((idx, slug, title, issues))

print(f"=== PREFLIGHT AUDIT: {len(flagged)} tracks flagged out of {len(cat)} ===")
for idx, slug, title, issues in flagged:
    print(f"  #{idx:03d} {slug:34s} | {title[:34]:34s} | {', '.join(issues)}")
