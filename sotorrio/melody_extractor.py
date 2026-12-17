"""Music-theory-aware melody extraction for classical, jazz, and popular MIDIs.

Two-stage extraction:
1. Dedicated Lead/Vocal Track Detection:
   Detects if the MIDI already contains an explicit monophonic vocal/lead track
   (via track name, GM instrument program, monophony ratio, and pitch tessitura).
2. Polyphonic Voice-Leading Stream Segregation (Viterbi Dynamic Programming):
   For piano, guitar, or multi-voice scores, finds the optimal cantabile melodic
   stream using:
   - Voice-leading proximity (stepwise motion & vocal intervals rewarded)
   - Durational salience (sustained cantabile notes beat rapid accompaniment figures)
   - Velocity/dynamic voicing (pairs powerfully with Pianist Transformer)
   - Sustained-note protection (prevents accompaniment arpeggios from hijacking held notes)
   - Register & harmonic-slice salience (handles both top-voice & inner-voice melodies)

Every unselected note is preserved cleanly in the backing tracks (zero notes dropped).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import math
import numpy as np
import pretty_midi

from sotorrio.config import SYLLABLE_BY_PC

LEAD_NAME_KEYWORDS = (
    "vocal", "voice", "melody", "lead", "sing", "soprano", "alto", "tenor",
    "flute", "violin", "oboe", "sax", "trumpet", "clarinet", "solo", "cantus",
)
BASS_NAME_KEYWORDS = ("bass", "cello", "tuba", "contrabass", "drum", "perc")

# GM programs typically carrying a solo melodic line
LEAD_GM_PROGRAMS = set(range(40, 43)) | set(range(52, 55)) | set(range(64, 76)) | set(range(80, 88))


@dataclass
class ExtractionResult:
    melody: List[pretty_midi.Note]
    backing_instruments: List[pretty_midi.Instrument]
    end_time: float
    mode: str                          # "dedicated_track" | "viterbi_polyphonic"
    source_track_idx: Optional[int]
    mean_interval_st: float
    chromatic_classes: int             # number of distinct pitch classes (1..12)
    syllable_counts: Dict[str, int] = field(default_factory=dict)


def _monophony_ratio(notes: List[pretty_midi.Note], tol: float = 0.035) -> float:
    if len(notes) <= 1:
        return 1.0
    s = sorted(notes, key=lambda n: n.start)
    simul = sum(1 for i in range(1, len(s)) if (s[i].start - s[i - 1].start) <= tol)
    return 1.0 - (simul / len(s))


def detect_dedicated_lead_track(pm: pretty_midi.PrettyMIDI) -> Optional[int]:
    """Return index of a dedicated monophonic vocal/lead track if one clearly exists."""
    non_drum = [(i, inst) for i, inst in enumerate(pm.instruments) if not inst.is_drum and len(inst.notes) >= 12]
    if len(non_drum) < 2:
        return None

    total_dur = max(1.0, pm.get_end_time())
    best_idx = None
    best_score = -1e9

    for i, inst in non_drum:
        name = (inst.name or "").lower()
        if any(k in name for k in BASS_NAME_KEYWORDS):
            continue

        is_explicit_melody = any(k in name for k in ("melody", "vocal", "voice", "singer", "lead", "soprano", "alto", "tenor", "baritone"))

        mono = _monophony_ratio(inst.notes)
        if mono < (0.80 if is_explicit_melody else 0.88):
            continue

        pitches = np.array([n.pitch for n in inst.notes], dtype=np.float64)
        med_p = float(np.median(pitches))
        if med_p < (44 if is_explicit_melody else 50):
            continue

        span = max(n.end for n in inst.notes) - min(n.start for n in inst.notes)
        coverage = span / total_dur
        if coverage < (0.15 if is_explicit_melody else 0.35):
            continue

        score = 0.0
        if is_explicit_melody:
            score += 12.0
        elif any(k in name for k in LEAD_NAME_KEYWORDS):
            score += 5.0
        if inst.program in LEAD_GM_PROGRAMS:
            score += 3.0
        score += 3.0 * mono
        score += 2.0 * min(1.0, coverage)
        # Prefer vocal tessitura (MIDI 58..82)
        if 58 <= med_p <= 82:
            score += 2.0

        # Require explicit lead cue OR clear monophonic track among polyphonic/3+ tracks
        has_cue = any(k in name for k in LEAD_NAME_KEYWORDS) or (inst.program in LEAD_GM_PROGRAMS)
        if (has_cue and score >= 6.5) or (len(non_drum) >= 3 and mono >= 0.95 and score >= 6.5):
            if score > best_score:
                best_score = score
                best_idx = i

    return best_idx


def _voice_leading_transition(prev_n: pretty_midi.Note, cur_n: pretty_midi.Note) -> float:
    """Music-theory voice-leading score between consecutive candidate melody notes."""
    interval = abs(cur_n.pitch - prev_n.pitch)
    if interval == 0:
        iv_score = 1.1
    elif interval <= 2:
        iv_score = 2.4   # stepwise motion (strongest cantabile signal)
    elif interval <= 5:
        iv_score = 1.7   # 3rd / 4th
    elif interval <= 9:
        iv_score = 0.5   # 5th / 6th
    elif interval <= 12:
        iv_score = -0.4  # octave / 7th
    else:
        iv_score = -0.4 - 0.50 * (interval - 12)  # heavy penalty for >1 octave jump

    gap = cur_n.start - prev_n.end
    # Continuity / overlap physics
    if -0.06 <= gap <= 0.12:
        time_score = 1.6  # clean legato handoff
    elif 0.12 < gap <= 1.2:
        time_score = 0.6  # natural phrase breath
    elif gap > 1.2:
        time_score = -0.3 * min(4.0, gap - 1.2)
    else:
        # cur_n starts while prev_n is STILL actively sustaining!
        overlap = -gap
        prev_dur = prev_n.end - prev_n.start
        cur_dur = cur_n.end - cur_n.start
        if overlap > 0.08 and cur_n.pitch < prev_n.pitch:
            # Accompaniment note sounding underneath a held cantabile melody note!
            time_score = -7.5
        elif overlap > 0.08 and cur_dur < prev_dur * 0.65:
            time_score = -2.5
        elif overlap > 0.08:
            time_score = -0.8
        else:
            time_score = 0.8

    return iv_score + time_score


def extract_viterbi_melody(
    pm: pretty_midi.PrettyMIDI,
    slice_tol: float = 0.038,
    cross_hand: bool = False,
) -> ExtractionResult:
    """Extract the optimal cantabile melodic stream via Viterbi dynamic programming."""
    non_drum = [(i, inst) for i, inst in enumerate(pm.instruments) if not inst.is_drum and len(inst.notes) > 0]
    if not non_drum:
        return ExtractionResult([], [], pm.get_end_time(), "empty", None, 0.0, 0)

    # Identify candidate melody source tracks:
    # By default use the highest-median-pitch track (typically right hand / Track 0);
    # if cross_hand=True (or single-track piano MIDI), pool all non-drum tracks.
    if cross_hand or len(non_drum) == 1:
        pool_indices = {i for i, _ in non_drum}
    else:
        top_idx = max(non_drum, key=lambda pair: float(np.median([n.pitch for n in pair[1].notes])))[0]
        pool_indices = {top_idx}

    # Tag every note in pool with (track_idx, note_idx, note)
    tagged: List[Tuple[int, int, pretty_midi.Note]] = []
    for i, inst in non_drum:
        if i in pool_indices:
            for ni, n in enumerate(inst.notes):
                tagged.append((i, ni, n))
    tagged.sort(key=lambda x: (x[2].start, -x[2].pitch))

    # Group into onset slices
    slices: List[List[Tuple[int, int, pretty_midi.Note]]] = []
    idx = 0
    while idx < len(tagged):
        t0 = tagged[idx][2].start
        grp = [tagged[idx]]
        j = idx + 1
        while j < len(tagged) and (tagged[j][2].start - t0) <= slice_tol:
            grp.append(tagged[j])
            j += 1
        grp.sort(key=lambda x: -x[2].pitch)
        # Skip pure left-hand bass accompaniment slices (all notes below E3 / MIDI 52)
        if grp[0][2].pitch >= 52:
            slices.append(grp)
        idx = j

    # Build candidate list per slice: top 3 notes (sorted high->low) + None (SKIP state: hold previous melody note)
    # State at step t is (last_selected_note_ref) where we track active candidates + SKIP
    # To keep DP exact and fast O(T * K^2), we store up to 4 states per slice:
    # - states 0..k-1: select candidate c in current slice
    # - state k (SKIP): keep the best sustaining note from previous slice
    T = len(slices)
    if T == 0:
        return ExtractionResult([], list(pm.instruments), pm.get_end_time(), "empty", None, 0.0, 0)

    # Build CC64 sustain-pedal intervals per instrument so pedaled melody notes
    # stay acoustically protected from soft inner arpeggios (e.g. Schubert Op. 90/3)
    pedal_releases: Dict[int, List[Tuple[float, float]]] = {}
    for ti, inst in enumerate(pm.instruments):
        ccs = sorted([c for c in inst.control_changes if c.number == 64], key=lambda c: c.time)
        spans = []
        down_t = None
        for c in ccs:
            if c.value >= 64 and down_t is None:
                down_t = c.time
            elif c.value < 64 and down_t is not None:
                spans.append((down_t, c.time))
                down_t = None
        if down_t is not None:
            spans.append((down_t, pm.get_end_time()))
        pedal_releases[ti] = spans

    def effective_end(ti: int, note: pretty_midi.Note) -> float:
        end_t = note.end
        for p_st, p_en in pedal_releases.get(ti, ()):
            if p_st - 0.05 <= note.end <= p_en:
                end_t = max(end_t, min(p_en, note.start + 4.5))
                break
        return end_t

    # Precompute emission scores for each candidate in each slice
    cands_per_slice: List[List[Tuple[int, int, pretty_midi.Note, float]]] = []
    for grp in slices:
        vels = [x[2].velocity for x in grp]
        mean_v = float(np.mean(vels)) if vels else 64.0
        cands = []
        for rank, (ti, ni, n) in enumerate(grp[:3]):
            dur = max(0.02, n.end - n.start)
            # 1. Slice pitch rank (top voice favored, inner voices still viable!)
            rank_score = [2.6, 1.1, 0.0][rank]
            # 2. Durational salience (cantabile held notes >> rapid accompaniment 16ths)
            dur_score = 3.2 * math.log1p(min(dur, 3.0))
            # 3. Dynamic/velocity voicing salience
            vel_score = 1.8 * ((n.velocity - mean_v) / 22.0)
            # 4. Vocal register prior (penalize deep bass notes < MIDI 48)
            if n.pitch < 48:
                reg_score = -4.0 - 0.3 * (48 - n.pitch)
            elif 55 <= n.pitch <= 86:
                reg_score = 1.0
            else:
                reg_score = 0.0
            em = rank_score + dur_score + vel_score + reg_score
            cands.append((ti, ni, n, em))
        cands_per_slice.append(cands)

    # DP tables:
    # dp[t] is a list of (score, note_tuple_or_None_if_from_prev, selected_in_this_slice_bool, prev_state_idx)
    # note_tuple = (ti, ni, note)
    dp_scores: List[List[float]] = []
    dp_notes: List[List[Tuple[int, int, pretty_midi.Note]]] = []
    dp_picked: List[List[bool]] = []
    dp_back: List[List[int]] = []

    # Initialize t = 0
    dp_scores.append([c[3] for c in cands_per_slice[0]])
    dp_notes.append([(c[0], c[1], c[2]) for c in cands_per_slice[0]])
    dp_picked.append([True for _ in cands_per_slice[0]])
    dp_back.append([-1 for _ in cands_per_slice[0]])

    for t in range(1, T):
        cur_cands = cands_per_slice[t]
        prev_scores = dp_scores[t - 1]
        prev_notes = dp_notes[t - 1]
        slice_t = cur_cands[0][2].start

        scores_t: List[float] = []
        notes_t: List[Tuple[int, int, pretty_midi.Note]] = []
        picked_t: List[bool] = []
        back_t: List[int] = []

        # Transitions into picking candidate c in slice t
        for ti, ni, cur_n, em in cur_cands:
            best_s = -1e18
            best_p = 0
            for p_idx, p_score in enumerate(prev_scores):
                tr = _voice_leading_transition(prev_notes[p_idx][2], cur_n)
                s = p_score + tr + em
                if s > best_s:
                    best_s = s
                    best_p = p_idx
            scores_t.append(best_s)
            notes_t.append((ti, ni, cur_n))
            picked_t.append(True)
            back_t.append(best_p)

        # SKIP state: if any previous state's note is STILL sustaining (including via
        # CC64 sustain pedal!), or if the current slice is clearly a lower/softer
        # arpeggio dip underneath the active melody register, protect the melody!
        best_skip_s = -1e18
        best_skip_p = -1
        top_slice_n = cur_cands[0][2]
        top_slice_pitch = top_slice_n.pitch
        top_slice_dur = top_slice_n.end - top_slice_n.start
        for p_idx, p_score in enumerate(prev_scores):
            pti, _, pn = prev_notes[p_idx]
            eff_end = effective_end(pti, pn)
            key_sustaining = pn.end > slice_t + 0.05
            pedal_sustaining = (eff_end > slice_t + 0.05) and (top_slice_dur < 0.45)
            is_sustaining = key_sustaining or pedal_sustaining
            is_arpeggio_dip = (
                (slice_t - pn.start) < 2.8
                and top_slice_pitch <= pn.pitch - 3
                and top_slice_dur < 0.45
                and (top_slice_n.velocity <= pn.velocity - 5 or top_slice_dur < 0.16)
            )
            if is_sustaining or is_arpeggio_dip:
                # Reward holding the melody note above accompaniment arpeggios!
                if top_slice_pitch < pn.pitch:
                    bonus = 11.5 if is_sustaining else 8.5
                else:
                    bonus = 2.0
                s = p_score + bonus
                if s > best_skip_s:
                    best_skip_s = s
                    best_skip_p = p_idx
        if best_skip_p >= 0:
            scores_t.append(best_skip_s)
            notes_t.append(prev_notes[best_skip_p])
            picked_t.append(False)
            back_t.append(best_skip_p)

        dp_scores.append(scores_t)
        dp_notes.append(notes_t)
        dp_picked.append(picked_t)
        dp_back.append(back_t)

    # Backtrack optimal path
    best_last = int(np.argmax(dp_scores[-1]))
    selected_ids: Set[Tuple[int, int]] = set()
    melody: List[pretty_midi.Note] = []

    cur_s = best_last
    for t in range(T - 1, -1, -1):
        if dp_picked[t][cur_s]:
            ti, ni, n = dp_notes[t][cur_s]
            selected_ids.add((ti, ni))
            melody.append(pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end))
        cur_s = dp_back[t][cur_s]

    melody.reverse()

    # Enforce strict monophony on extracted melody (clean legato trim on overlap)
    for k in range(len(melody) - 1):
        if melody[k].end > melody[k + 1].start:
            melody[k].end = max(melody[k].start + 0.04, melody[k + 1].start - 0.005)

    # Build backing instruments containing ALL unselected notes + preserving all CCs (like CC64!)
    backing_insts: List[pretty_midi.Instrument] = []
    for i, inst in enumerate(pm.instruments):
        new_inst = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
        new_inst.control_changes = list(inst.control_changes)
        new_inst.pitch_bends = list(inst.pitch_bends)
        for ni, n in enumerate(inst.notes):
            if (i, ni) not in selected_ids:
                new_inst.notes.append(pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end))
        if new_inst.notes:
            backing_insts.append(new_inst)

    return _finalize_result(melody, backing_insts, pm.get_end_time(), "viterbi_polyphonic", None)


def _finalize_result(
    melody: List[pretty_midi.Note],
    backing_insts: List[pretty_midi.Instrument],
    end_time: float,
    mode: str,
    src_idx: Optional[int],
) -> ExtractionResult:
    intervals = [abs(melody[i].pitch - melody[i - 1].pitch) for i in range(1, len(melody))]
    mean_iv = float(np.mean(intervals)) if intervals else 0.0
    syl_counts: Dict[str, int] = {}
    for n in melody:
        name = SYLLABLE_BY_PC[n.pitch % 12].name
        syl_counts[name] = syl_counts.get(name, 0) + 1
    return ExtractionResult(
        melody=melody,
        backing_instruments=backing_insts,
        end_time=end_time,
        mode=mode,
        source_track_idx=src_idx,
        mean_interval_st=mean_iv,
        chromatic_classes=len(syl_counts),
        syllable_counts=syl_counts,
    )


def extract_melody(midi_path: str, cross_hand: bool = False) -> ExtractionResult:
    """Main entry point: automatically chooses dedicated lead detection or Viterbi voice-leading."""
    pm = pretty_midi.PrettyMIDI(midi_path)
    lead_idx = detect_dedicated_lead_track(pm)
    if lead_idx is not None:
        inst = pm.instruments[lead_idx]
        melody = sorted(
            [pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end) for n in inst.notes],
            key=lambda n: n.start,
        )
        for k in range(len(melody) - 1):
            if melody[k].end > melody[k + 1].start:
                melody[k].end = max(melody[k].start + 0.04, melody[k + 1].start - 0.005)
        backing = [ins for idx, ins in enumerate(pm.instruments) if idx != lead_idx and ins.notes]
        return _finalize_result(melody, backing, pm.get_end_time(), "dedicated_track", lead_idx)

    return extract_viterbi_melody(pm, cross_hand=cross_hand)


def clean_inner_voice_dips(notes: List[pretty_midi.Note]) -> List[pretty_midi.Note]:
    """Remove brief accompaniment intrusions dipping >= 9 semitones below both neighbors."""
    if len(notes) < 3:
        return notes
    cleaned = [notes[0]]
    for i in range(1, len(notes) - 1):
        prev_n = cleaned[-1]
        cur_n = notes[i]
        next_n = notes[i + 1]
        dur = cur_n.end - cur_n.start
        if (
            dur < 0.16
            and (prev_n.pitch - cur_n.pitch) >= 9
            and (next_n.pitch - cur_n.pitch) >= 9
        ):
            continue
        cleaned.append(cur_n)
    cleaned.append(notes[-1])
    return cleaned


def simplify_for_singing(notes: List[pretty_midi.Note]) -> List[pretty_midi.Note]:
    """Transform a virtuosic instrumental piano melody into a cantabile vocal line.

    Apply ONLY to instrumental adaptations (never to vocal-origin scores):
      1. Collapse trills & mordents (>=3 fast alternating notes within 2 semitones)
         into a single sustained principal note.
      2. Vocal tacet on rapid piano runs/cadenzas (>=4 consecutive notes faster
         than ~5 notes/sec), re-entering cleanly on the arrival note.
      3. Drop isolated ultra-short grace notes (<0.13s IOI and <0.16s duration).
    """
    notes = clean_inner_voice_dips(notes)
    if len(notes) < 3:
        return notes

    def ioi(seq, idx):
        if idx + 1 < len(seq):
            return max(0.01, seq[idx + 1].start - seq[idx].start)
        return max(0.01, seq[idx].end - seq[idx].start)

    out1: List[pretty_midi.Note] = []
    i = 0
    while i < len(notes):
        j = i
        p_min = notes[i].pitch
        p_max = notes[i].pitch
        while j < len(notes) and ioi(notes, j) < 0.16:
            cand_min = min(p_min, notes[j].pitch)
            cand_max = max(p_max, notes[j].pitch)
            if cand_max - cand_min <= 2:
                p_min, p_max = cand_min, cand_max
                j += 1
            else:
                break
        if j < len(notes) and j > i and min(p_min, notes[j].pitch) >= p_max - 2 and max(p_max, notes[j].pitch) <= p_min + 2:
            j += 1

        span = notes[i:j]
        unique_p = sorted(set(x.pitch for x in span))
        if len(span) >= 3 and len(unique_p) == 2 and (unique_p[1] - unique_p[0]) <= 2:
            principal = unique_p[0]
            vel = int(np.median([x.velocity for x in span]))
            out1.append(pretty_midi.Note(
                velocity=vel,
                pitch=principal,
                start=span[0].start,
                end=span[-1].end,
            ))
            i = j
        else:
            out1.append(notes[i])
            i += 1

    out2: List[pretty_midi.Note] = []
    i = 0
    while i < len(out1):
        j = i
        while j < len(out1) and ioi(out1, j) < 0.20:
            j += 1
        if (j - i) >= 4:
            i = j
        else:
            out2.append(out1[i])
            i += 1

    out3: List[pretty_midi.Note] = []
    for idx, note in enumerate(out2):
        if ioi(out2, idx) < 0.13 and (note.end - note.start) < 0.16:
            continue
        out3.append(note)

    return out3
