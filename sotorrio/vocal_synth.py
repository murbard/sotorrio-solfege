"""Bel canto phrase splitting, uniform phrase octave alignment, SoulX-Singer
score metadata encoding, and concert-hall vocal reverb.
"""

import subprocess
from typing import List, Tuple

import pretty_midi

from sotorrio.config import SAMPLE_RATE, SYLLABLE_BY_PC


def split_into_phrases(
    notes: List[pretty_midi.Note],
    max_phrase_sec: float = 18.0,
    rest_split_sec: float = 0.65,
) -> List[List[pretty_midi.Note]]:
    """Split a monophonic note list into natural vocal phrases."""
    if not notes:
        return []

    phrases: List[List[pretty_midi.Note]] = []
    cur: List[pretty_midi.Note] = [notes[0]]

    for n in notes[1:]:
        prev = cur[-1]
        gap = n.start - prev.end
        cur_dur = n.end - cur[0].start

        if gap >= rest_split_sec or (cur_dur > max_phrase_sec and len(cur) >= 3):
            phrases.append(cur)
            cur = [n]
        else:
            cur.append(n)

    if cur:
        phrases.append(cur)
    return phrases


def phrase_to_soulx_meta(
    phrase: List[pretty_midi.Note],
    phrase_id: str,
    min_pitch: int = 53,
    max_pitch: int = 84,
    lead_pad: float = 0.18,
    tail_pad: float = 0.28,
) -> Tuple[dict, float]:
    """Convert a musical phrase of MIDI notes into SoulX-Singer score metadata.

    Selects one uniform octave shift (-24/-12/0/+12/+24) for the entire phrase
    before wrapping isolated outliers, eliminating mid-phrase octave jumps, and
    bridges intra-phrase gaps < 0.45s for seamless bel canto legato.
    """
    t0 = phrase[0].start
    origin_sec = t0 - lead_pad

    durs: List[str] = [f"{lead_pad:.3f}"]
    phs: List[str] = ["<SP>"]
    pitches: List[str] = ["0"]
    types: List[str] = ["1"]
    texts: List[str] = ["<SP>"]

    ph_pitches = [n.pitch for n in phrase]
    best_ph_oct = 0
    best_ph_out = 10**9
    for cand_oct in (0, -12, 12, -24, 24):
        out_cnt = sum(1 for x in ph_pitches if (x + cand_oct < min_pitch or x + cand_oct > max_pitch))
        if (out_cnt, abs(cand_oct)) < (best_ph_out, abs(best_ph_oct)):
            best_ph_out = out_cnt
            best_ph_oct = cand_oct

    cursor = t0
    for idx, n in enumerate(phrase):
        gap = n.start - cursor
        if gap >= 0.45:
            durs.append(f"{gap:.3f}")
            phs.append("<SP>")
            pitches.append("0")
            types.append("1")
            texts.append("<SP>")
            cursor = n.start

        end_t = n.end
        if idx + 1 < len(phrase) and (phrase[idx + 1].start - end_t) < 0.45:
            end_t = max(end_t, phrase[idx + 1].start)
        dur = max(0.08, end_t - cursor)

        p = n.pitch + best_ph_oct
        while p > max_pitch:
            p -= 12
        while p < min_pitch:
            p += 12

        syl = SYLLABLE_BY_PC[p % 12]
        durs.append(f"{dur:.3f}")
        phs.append(syl.phoneme)
        pitches.append(str(p))
        types.append("2")
        texts.append(syl.name)
        cursor += dur

    durs.append(f"{tail_pad:.3f}")
    phs.append("<SP>")
    pitches.append("0")
    types.append("1")
    texts.append("<SP>")

    total_sec = sum(float(x) for x in durs)
    total_ms = int(round(total_sec * 1000))
    n_frames = int(round(total_sec * SAMPLE_RATE / 480))

    meta = {
        "index": phrase_id,
        "language": "English",
        "time": [0, total_ms],
        "duration": " ".join(durs),
        "text": " ".join(texts),
        "phoneme": " ".join(phs),
        "note_pitch": " ".join(pitches),
        "note_type": " ".join(types),
        "f0": " ".join(["0.0"] * n_frames),
    }
    return meta, origin_sec


def add_concert_reverb_sox(in_wav: str, out_wav: str) -> None:
    """Apply subtle concert-hall vocal reverb and resample to 44.1 kHz stereo."""
    cmd = [
        "sox",
        in_wav,
        "-r", "44100",
        "-c", "2",
        out_wav,
        "reverb", "32", "50", "65", "100", "15", "0",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"sox reverb failed: {res.stderr}")
