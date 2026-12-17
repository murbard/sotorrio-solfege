"""Spec-compliant SoundFont 2.01 (.sf2) binary writer.

Supports:
- Multiple presets and instruments
- 16-bit PCM mono/stereo samples with seamless sustain+release looping
- Per-zone keyRange, velRange, rootKey, fineTune, ADSR envelopes, filter,
  delayed vibrato LFO, pan, chorus, and reverb sends
- Standard SF2 2.01 RIFF/sfbk structure compatible with FluidSynth, MuseScore,
  TiMidity++, Polyphone, and DAWs.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import math
import struct
import numpy as np


# SF2 Generator Operator IDs (SoundFont 2.01 spec, Section 8.1.2)
GEN_START_ADDRS_OFFSET = 0
GEN_END_ADDRS_OFFSET = 1
GEN_STARTLOOP_ADDRS_OFFSET = 2
GEN_ENDLOOP_ADDRS_OFFSET = 3
GEN_MOD_LFO_TO_PITCH = 5
GEN_VIB_LFO_TO_PITCH = 6       # cents (100 = 1 semitone)
GEN_INITIAL_FILTER_FC = 8      # absolute cents (8.176 Hz * 2^(x/1200))
GEN_INITIAL_FILTER_Q = 9       # centibels
GEN_CHORUS_EFFECTS_SEND = 15   # 0.1% units (0..1000)
GEN_REVERB_EFFECTS_SEND = 16   # 0.1% units (0..1000)
GEN_PAN = 17                   # 0.1% units (-500..+500)
GEN_DELAY_VIB_LFO = 23         # timecents
GEN_FREQ_VIB_LFO = 24          # absolute cents (8.176 Hz * 2^(x/1200))
GEN_DELAY_VOL_ENV = 33         # timecents
GEN_ATTACK_VOL_ENV = 34        # timecents
GEN_HOLD_VOL_ENV = 35          # timecents
GEN_DECAY_VOL_ENV = 36         # timecents
GEN_SUSTAIN_VOL_ENV = 37       # centibels attenuation (0 = full, 1000 = -100dB)
GEN_RELEASE_VOL_ENV = 38       # timecents
GEN_INSTRUMENT = 41
GEN_KEY_RANGE = 43             # lo byte = min key, hi byte = max key
GEN_VEL_RANGE = 44             # lo byte = min vel, hi byte = max vel
GEN_INITIAL_ATTENUATION = 48   # centibels (0..1440)
GEN_COARSE_TUNE = 51           # semitones
GEN_FINE_TUNE = 52             # cents (-99..+99)
GEN_SAMPLE_ID = 53
GEN_SAMPLE_MODES = 54          # 0=no loop, 1=loop continuous, 3=loop sustain+release
GEN_SCALE_TUNING = 56          # cents per key (default 100)
GEN_EXCLUSIVE_CLASS = 57
GEN_OVERRIDING_ROOT_KEY = 58


def sec_to_timecents(seconds: float) -> int:
    """Convert seconds to SF2 timecents (1200 * log2(sec)), clamped to int16."""
    if seconds <= 1e-5:
        return -12000
    tc = int(round(1200.0 * math.log2(seconds)))
    return max(-12000, min(8000, tc))


def hz_to_cents(hz: float) -> int:
    """Convert frequency in Hz to SF2 absolute cents (1200 * log2(hz / 8.1757989156))."""
    hz = max(0.001, hz)
    c = int(round(1200.0 * math.log2(hz / 8.175798915643707)))
    return max(-16000, min(13500, c))


def range_to_word(lo: int, hi: int) -> int:
    """Pack (lo, hi) 0..127 range into SF2 unsigned 16-bit genAmount."""
    return (int(lo) & 0xFF) | ((int(hi) & 0xFF) << 8)


def _pad_name(name: str, length: int = 20) -> bytes:
    raw = name.encode("ascii", errors="replace")[: length - 1]
    return raw + b"\x00" * (length - len(raw))


def _chunk(tag: bytes, data: bytes) -> bytes:
    pad = b"\x00" if (len(data) % 2 == 1) else b""
    return tag + struct.pack("<I", len(data)) + data + pad


def _list_chunk(list_type: bytes, subchunks: List[bytes]) -> bytes:
    body = list_type + b"".join(subchunks)
    return _chunk(b"LIST", body)


@dataclass
class SF2Sample:
    name: str
    data: np.ndarray          # int16 1-D array
    sample_rate: int
    original_pitch: int       # MIDI note 0..127
    pitch_correction: int = 0 # cents (-128..127)
    loop_start: int = 0       # sample index relative to sample start
    loop_end: int = 0         # sample index relative to sample start
    sample_link: int = 0
    sample_type: int = 1      # 1=mono, 2=right, 4=left


@dataclass
class SF2Zone:
    generators: List[Tuple[int, int]] = field(default_factory=list)
    # Note: for instrument zones, GEN_SAMPLE_ID must be last;
    # for preset zones, GEN_INSTRUMENT must be last.


@dataclass
class SF2Instrument:
    name: str
    global_zone: Optional[SF2Zone] = None
    zones: List[SF2Zone] = field(default_factory=list)


@dataclass
class SF2Preset:
    name: str
    preset: int               # MIDI program number (0..127)
    bank: int = 0             # MIDI bank (0..128)
    global_zone: Optional[SF2Zone] = None
    zones: List[SF2Zone] = field(default_factory=list)


class SF2Builder:
    """Assembles samples, instruments, and presets into a valid SF2 2.01 file."""

    def __init__(
        self,
        name: str = "Sotorrio Solfege",
        author: str = "Antigravity Audio Lab",
        comment: str = "Sung Sotorrio 12-tone solfege covering 88 piano keys",
    ):
        self.name = name
        self.author = author
        self.comment = comment
        self.samples: List[SF2Sample] = []
        self.instruments: List[SF2Instrument] = []
        self.presets: List[SF2Preset] = []

    def add_sample(self, sample: SF2Sample) -> int:
        idx = len(self.samples)
        self.samples.append(sample)
        return idx

    def add_instrument(self, inst: SF2Instrument) -> int:
        idx = len(self.instruments)
        self.instruments.append(inst)
        return idx

    def add_preset(self, preset: SF2Preset) -> int:
        idx = len(self.presets)
        self.presets.append(preset)
        return idx

    def write(self, path: str) -> None:
        # 1. INFO chunk
        def _zstr(s: str) -> bytes:
            b = s.encode("ascii", errors="replace") + b"\x00"
            if len(b) % 2 == 1:
                b += b"\x00"
            return b

        info_sub = [
            _chunk(b"ifil", struct.pack("<HH", 2, 1)),
            _chunk(b"isng", _zstr("EMU8000")),
            _chunk(b"INAM", _zstr(self.name)),
            _chunk(b"IENG", _zstr(self.author)),
            _chunk(b"ISFT", _zstr("SotorrioSF2Builder 1.0")),
            _chunk(b"ICMT", _zstr(self.comment)),
        ]
        info_chunk = _list_chunk(b"INFO", info_sub)

        # 2. sdta chunk (concatenated int16 samples with 46 zero-sample padding after each)
        smpl_parts: List[bytes] = []
        shdr_records: List[bytes] = []
        offset = 0
        pad_zeros = np.zeros(46, dtype=np.int16).tobytes()

        for s in self.samples:
            pcm = np.ascontiguousarray(s.data, dtype=np.int16)
            n = len(pcm)
            start = offset
            end = offset + n
            ls = offset + max(0, min(s.loop_start, n - 1))
            le = offset + max(0, min(s.loop_end, n - 1))
            if le <= ls:
                ls = start
                le = max(start + 1, end - 1)
            smpl_parts.append(pcm.tobytes())
            smpl_parts.append(pad_zeros)
            offset = end + 46

            shdr_records.append(
                struct.pack(
                    "<20sIIIIIBbHH",
                    _pad_name(s.name),
                    start,
                    end,
                    ls,
                    le,
                    s.sample_rate,
                    s.original_pitch & 0x7F,
                    max(-128, min(127, s.pitch_correction)),
                    s.sample_link,
                    s.sample_type,
                )
            )

        # Terminal EOS sample header
        shdr_records.append(
            struct.pack("<20sIIIIIBbHH", _pad_name("EOS"), 0, 0, 0, 0, 0, 0, 0, 0, 0)
        )

        sdta_chunk = _list_chunk(b"sdta", [_chunk(b"smpl", b"".join(smpl_parts))])

        # 3. pdta chunk
        # Presets (phdr, pbag, pmod, pgen)
        phdr_records: List[bytes] = []
        pbag_records: List[bytes] = []
        pgen_records: List[bytes] = []

        # Sort presets by (bank, preset) per SF2 spec recommendation
        sorted_presets = sorted(self.presets, key=lambda p: (p.bank, p.preset))
        for p in sorted_presets:
            bag_idx = len(pbag_records)
            phdr_records.append(
                struct.pack(
                    "<20sHHHIII",
                    _pad_name(p.name),
                    p.preset,
                    p.bank,
                    bag_idx,
                    0,
                    0,
                    0,
                )
            )
            all_zones: List[SF2Zone] = []
            if p.global_zone is not None:
                all_zones.append(p.global_zone)
            all_zones.extend(p.zones)
            for z in all_zones:
                gen_idx = len(pgen_records)
                pbag_records.append(struct.pack("<HH", gen_idx, 0))
                for op, val in z.generators:
                    if op in (GEN_KEY_RANGE, GEN_VEL_RANGE, GEN_INSTRUMENT, GEN_SAMPLE_ID, GEN_SAMPLE_MODES):
                        pgen_records.append(struct.pack("<HH", op, val & 0xFFFF))
                    else:
                        pgen_records.append(struct.pack("<Hh", op, max(-32768, min(32767, int(val)))))

        # Terminal EOP, pbag, pmod, pgen
        phdr_records.append(
            struct.pack("<20sHHHIII", _pad_name("EOP"), 255, 255, len(pbag_records), 0, 0, 0)
        )
        pbag_records.append(struct.pack("<HH", len(pgen_records), 0))
        pmod_records = [struct.pack("<HHhHH", 0, 0, 0, 0, 0)]
        pgen_records.append(struct.pack("<HH", 0, 0))

        # Instruments (inst, ibag, imod, igen)
        inst_records: List[bytes] = []
        ibag_records: List[bytes] = []
        igen_records: List[bytes] = []

        for ins in self.instruments:
            bag_idx = len(ibag_records)
            inst_records.append(struct.pack("<20sH", _pad_name(ins.name), bag_idx))
            all_zones = []
            if ins.global_zone is not None:
                all_zones.append(ins.global_zone)
            all_zones.extend(ins.zones)
            for z in all_zones:
                gen_idx = len(igen_records)
                ibag_records.append(struct.pack("<HH", gen_idx, 0))
                for op, val in z.generators:
                    if op in (GEN_KEY_RANGE, GEN_VEL_RANGE, GEN_INSTRUMENT, GEN_SAMPLE_ID, GEN_SAMPLE_MODES):
                        igen_records.append(struct.pack("<HH", op, val & 0xFFFF))
                    else:
                        igen_records.append(struct.pack("<Hh", op, max(-32768, min(32767, int(val)))))

        # Terminal EOI, ibag, imod, igen
        inst_records.append(struct.pack("<20sH", _pad_name("EOI"), len(ibag_records)))
        ibag_records.append(struct.pack("<HH", len(igen_records), 0))
        imod_records = [struct.pack("<HHhHH", 0, 0, 0, 0, 0)]
        igen_records.append(struct.pack("<HH", 0, 0))

        pdta_sub = [
            _chunk(b"phdr", b"".join(phdr_records)),
            _chunk(b"pbag", b"".join(pbag_records)),
            _chunk(b"pmod", b"".join(pmod_records)),
            _chunk(b"pgen", b"".join(pgen_records)),
            _chunk(b"inst", b"".join(inst_records)),
            _chunk(b"ibag", b"".join(ibag_records)),
            _chunk(b"imod", b"".join(imod_records)),
            _chunk(b"igen", b"".join(igen_records)),
            _chunk(b"shdr", b"".join(shdr_records)),
        ]
        pdta_chunk = _list_chunk(b"pdta", pdta_sub)

        riff_body = b"sfbk" + info_chunk + sdta_chunk + pdta_chunk
        riff = _chunk(b"RIFF", riff_body)

        with open(path, "wb") as f:
            f.write(riff)
