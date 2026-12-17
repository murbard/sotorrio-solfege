"""Deep Multi-Track Selection & Octave-Fold Auditor across all 100 tracks.

Checks:
  1. Every multi-track MIDI: shows selected track vs all candidate tracks so
     we can verify ZERO tracks picked a flute/FX/accompaniment over the melody.
  2. Every track's folded-duration % under its assigned voice vs the BEST
     available voice (catching soprano 18st tracks that would have ~0% folds
     on alto/tenor/bass 22st!).
"""

import json
import pretty_midi

from sotorrio.build_collection_100 import find_optimal_transposition
from sotorrio.melody_extractor import extract_melody
from sotorrio.render_album import PITCH_BOUNDS
from sotorrio.render_maestro_salamander import simplify_for_singing

with open("collection_100/catalog_100.json") as f:
    cat = json.load(f)

print("=== 1. MULTI-TRACK SELECTION AUDIT ===")
for i, c in enumerate(cat, 1):
    if c["source_type"] == "maestro":
        continue
    pm = pretty_midi.PrettyMIDI(c["midi_path"])
    non_empty = [(ti, inst) for ti, inst in enumerate(pm.instruments) if not inst.is_drum and inst.notes]
    if len(non_empty) < 2:
        continue
    res = extract_melody(c["midi_path"])
    sel = res.source_track_idx
    sel_info = f"trk[{sel}] prog={pm.instruments[sel].program} name={pm.instruments[sel].name!r}" if sel is not None else "VITERBI"
    others = ", ".join(f"[{ti}]{inst.name or 'p'+str(inst.program)}({len(inst.notes)})" for ti, inst in non_empty[:6])
    # Flag if selected track is a wind/FX while another track looks vocal/melody
    flag = ""
    if sel is not None and pm.instruments[sel].program in (73, 72, 98, 100, 80):
        flag = " <-- CHECK!"
    print(f"  #{i:03d} {c['slug']:32s} | {sel_info:36s} | all: {others}{flag}")

print("\n=== 2. HIGH OCTAVE-FOLD AUDIT (>10% duration folded) ===")
for i, c in enumerate(cat, 1):
    res = extract_melody(c["midi_path"])
    mel = simplify_for_singing(res.melody)
    ms = float(c.get("max_seconds", 0.0))
    if ms > 0:
        mel = [n for n in mel if n.start < ms]
    if not mel:
        continue
    total_dur = sum(max(0.05, n.end - n.start) for n in mel)
    v = c["voice"]
    lo, hi = PITCH_BOUNDS[v]
    v_sh, b_sh, nf = find_optimal_transposition(mel, lo, hi)
    fold_dur = sum(max(0.05, n.end - n.start) for n in mel if (n.pitch + v_sh < lo or n.pitch + v_sh > hi))
    pct = 100.0 * fold_dur / max(1e-6, total_dur)
    if pct > 10.0:
        # Check if alto/tenor (22st span) fixes it
        best_alt = None
        for av in ("alto", "tenor", "bass"):
            alo, ahi = PITCH_BOUNDS[av]
            avs, _, _ = find_optimal_transposition(mel, alo, ahi)
            afd = sum(max(0.05, n.end - n.start) for n in mel if (n.pitch + avs < alo or n.pitch + avs > ahi))
            apct = 100.0 * afd / max(1e-6, total_dur)
            if best_alt is None or apct < best_alt[1]:
                best_alt = (av, apct)
        print(f"  #{i:03d} {c['slug']:32s} | cur={v:7s} ({pct:4.1f}% folded) | best_alt={best_alt[0]} ({best_alt[1]:4.1f}%)")
