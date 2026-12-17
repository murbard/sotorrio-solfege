"""Render Chopin Op. 9 No. 2 piano backing through Salamander Grand Piano SF2
with authentic syncopated CC64 sustain pedaling and soft accompaniment voicing,
then remix both the direct SoulX-Singer and SoundFont vocal tracks.
"""

import subprocess
from typing import List
import pretty_midi

from sotorrio.render_chopin_sf2 import (
    mix_vocal_and_piano,
    split_melody_and_backing,
)

SALAMANDER_SF2 = "work/piano_sf2/SalamanderGrandPiano-SF2-V3+20200602/SalamanderGrandPiano-V3+20200602.sf2"


def build_pedaled_backing_midi(
    backing_notes: List[pretty_midi.Note],
    out_path: str,
) -> None:
    """Apply expressive accompaniment voicing + authentic syncopated CC64 pedaling."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    inst = pretty_midi.Instrument(program=0)

    notes = sorted(backing_notes, key=lambda n: (n.start, n.pitch))

    # Group simultaneous left-hand attacks (within 40ms)
    groups: List[List[pretty_midi.Note]] = []
    i = 0
    while i < len(notes):
        g = [notes[i]]
        t0 = notes[i].start
        j = i + 1
        while j < len(notes) and (notes[j].start - t0) <= 0.04:
            g.append(notes[j])
            j += 1
        groups.append(g)
        i = j

    # Identify harmonic bass beats (groups whose lowest note is a bass note <= MIDI 53
    # OR spaced >= 1.1s since last pedal change) for syncopated legato pedaling
    pedal_times: List[float] = []
    last_pedal_t = -10.0

    for g_idx, g in enumerate(groups):
        t0 = g[0].start
        min_p = min(n.pitch for n in g)
        is_bass_beat = (min_p <= 53 and (t0 - last_pedal_t) >= 0.75) or ((t0 - last_pedal_t) >= 1.25)

        if is_bass_beat:
            pedal_times.append(t0)
            last_pedal_t = t0

        # Expressive voicing: bass notes warm (~62), middle chords gentle pp/mp (~45..52)
        for idx_in_g, n in enumerate(sorted(g, key=lambda x: x.pitch)):
            if is_bass_beat and idx_in_g == 0 and n.pitch <= 55:
                vel = 64
            elif idx_in_g == len(g) - 1:
                vel = 52  # slight clarity on top accompaniment voice
            else:
                vel = 45  # warm, unobtrusive inner chord tones

            # Tiny natural chord micro-roll (0..10ms)
            roll = idx_in_g * 0.004
            inst.notes.append(
                pretty_midi.Note(
                    velocity=vel,
                    pitch=n.pitch,
                    start=n.start + roll,
                    end=max(n.end, n.start + roll + 0.20),
                )
            )

    # Emit syncopated legato CC64 sustain pedal events:
    # lift right at bass attack (-0.015s), depress right after (+0.035s)
    for k, pt in enumerate(pedal_times):
        if k > 0:
            inst.control_changes.append(
                pretty_midi.ControlChange(number=64, value=0, time=max(0.0, pt - 0.015))
            )
        inst.control_changes.append(
            pretty_midi.ControlChange(number=64, value=127, time=pt + 0.035)
        )

    # Final pedal release at end
    if notes:
        inst.control_changes.append(
            pretty_midi.ControlChange(number=64, value=0, time=notes[-1].end + 0.8)
        )

    pm.instruments.append(inst)
    pm.write(out_path)
    print(f"Wrote pedaled backing MIDI: {len(inst.notes)} notes, {len(pedal_times)} pedal cycles -> {out_path}")


def render_salamander(midi_path: str, wav_path: str) -> None:
    cmd = [
        "fluidsynth",
        "-ni",
        "-g", "1.1",
        "-r", "44100",
        "-o", "synth.reverb.active=1",
        "-o", "synth.reverb.room-size=0.65",
        "-o", "synth.reverb.damp=0.45",
        "-o", "synth.reverb.level=0.55",
        "-F", wav_path,
        SALAMANDER_SF2,
        midi_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"fluidsynth failed:\n{res.stderr}\n{res.stdout}")
    print(f"Rendered Salamander Grand Piano backing -> {wav_path}")


def main():
    _, backing, _ = split_melody_and_backing("demos/chopin_op9_no2.mid", melody_track=0)
    ped_mid = "demos/chopin/backing_pedaled.mid"
    ped_wav = "demos/chopin/piano_salamander_pedaled.wav"

    build_pedaled_backing_midi(backing, ped_mid)
    render_salamander(ped_mid, ped_wav)

    # Remix both direct SoulX-Singer and octave-down SoundFont over the Salamander piano
    mix_vocal_and_piano(
        "demos/chopin/vocal_soulx_soprano_wet.wav",
        ped_wav,
        "demos/chopin/chopin_op9_no2_soulx_soprano_salamander.wav",
        vocal_db=0.5,
        piano_db=-5.5,
    )
    mix_vocal_and_piano(
        "demos/chopin/vocal_sf2_octdown.wav",
        ped_wav,
        "demos/chopin/chopin_op9_no2_sf2_octdown_salamander.wav",
        vocal_db=0.0,
        piano_db=-5.5,
    )


if __name__ == "__main__":
    main()
