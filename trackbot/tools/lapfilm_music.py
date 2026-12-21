# lapfilm_music.py — a calm ambient track made from scratch (pure maths, so no copyright):
# soft pads, a slow piano-like arpeggio and a quiet bass, with a big soft reverb.
#
#   .venv\Scripts\python.exe trackbot\tools\lapfilm_music.py 600 results\lapfilm\music.wav

import sys
import wave

import numpy as np

SR = 44100
BPM = 66
BEAT = 60.0 / BPM

# a gentle loop: Dmaj9 - Bm9 - Gmaj9 - Asus2/E  (2 bars each, MIDI notes)
CHORDS = [
    (38, [62, 66, 69, 73, 76]),
    (35, [62, 66, 69, 71, 73]),
    (31, [62, 66, 67, 71, 74]),
    (33, [64, 69, 71, 73, 76]),
]


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def env_adsr(n, a, r):
    e = np.ones(n)
    na, nr = int(a * SR), int(r * SR)
    na, nr = min(na, n // 2), min(nr, n // 2)
    e[:na] = np.sin(np.linspace(0, np.pi / 2, na)) ** 2
    e[n - nr:] *= np.cos(np.linspace(0, np.pi / 2, nr)) ** 2
    return e


def pad_note(m, dur, rng):
    n = int(dur * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for ch, det in ((0, -0.06), (1, 0.06)):
        f = hz(m) * 2 ** (det / 12)
        lfo = 1 + 0.002 * np.sin(2 * np.pi * (0.2 + 0.1 * rng.random()) * t)
        ph = 2 * np.pi * f * np.cumsum(lfo) / SR
        out[:, ch] = np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)
    return out * env_adsr(n, dur * 0.35, dur * 0.4)[:, None]


def pluck(m, rng, pan):
    dur = 3.0
    n = int(dur * SR)
    t = np.arange(n) / SR
    f = hz(m)
    s = (np.sin(2 * np.pi * f * t) * np.exp(-t * 1.6)
         + 0.35 * np.sin(4 * np.pi * f * t) * np.exp(-t * 3.0)
         + 0.12 * np.sin(6 * np.pi * f * t) * np.exp(-t * 5.0))
    s *= np.minimum(1, t / 0.004)
    return np.stack([s * (1 - pan), s * pan], 1) * (0.7 + 0.3 * rng.random())


def reverb(x, seconds=3.5, wet=0.4, seed=1):
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    t = np.arange(n) / SR
    out = x * (1 - wet)
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-t * 6.9 / seconds)
        ir[: int(0.02 * SR)] = 0
        ir /= np.sqrt((ir ** 2).sum())
        block = 1 << 18
        size = 1 << int(np.ceil(np.log2(block + n)))
        IR = np.fft.rfft(ir, size)
        y = np.zeros(len(x) + n)
        for i in range(0, len(x), block):
            seg = x[i:i + block, ch]
            conv = np.fft.irfft(np.fft.rfft(seg, size) * IR, size)[: len(seg) + n]
            y[i:i + len(conv)] += conv
        out[:, ch] += wet * y[: len(x)] * 3.0
    return out


def make(seconds, seed=7):
    rng = np.random.default_rng(seed)
    total = int((seconds + 6) * SR)
    mix = np.zeros((total, 2))
    bar = 4 * BEAT
    chord_len = 2 * bar
    t, k = 0.0, 0
    while t < seconds + 2:
        bass, notes = CHORDS[k % len(CHORDS)]
        i0 = int(t * SR)
        # pad: whole chord, long overlap
        for m in notes[:4]:
            p = pad_note(m - 12, chord_len * 1.25, rng) * 0.05
            if i0 < total:
                end = min(total, i0 + len(p)); mix[i0:end] += p[: end - i0]
        # bass
        p = pad_note(bass, chord_len * 1.1, rng) * 0.09
        end = min(total, i0 + len(p)); mix[i0:end] += p[: end - i0]
        # arpeggio: sparse 8th notes, a little different every time
        section = (k // 8) % 3          # quieter / fuller / medium, so it breathes
        density = (0.35, 0.65, 0.5)[section]
        for step in range(16):
            if rng.random() < density or step == 0:
                m = notes[rng.integers(len(notes))] + (12 if rng.random() < 0.25 else 0)
                pl = pluck(m, rng, 0.3 + 0.4 * rng.random()) * 0.11
                j = i0 + int((step * BEAT / 2 + rng.normal(0, 0.008)) * SR)
                j = max(0, j)
                if j >= total:
                    continue
                end = min(total, j + len(pl)); mix[j:end] += pl[: end - j]
        t += chord_len
        k += 1
    mix = reverb(mix)
    n = int(seconds * SR)
    mix = mix[:n]
    fade_in, fade_out = int(4 * SR), int(8 * SR)
    mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    mix[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None] ** 2
    mix *= 0.8 / np.abs(mix).max()
    return mix


def save(path, mix):
    data = (mix * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes(data.tobytes())


if __name__ == "__main__":
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    out = sys.argv[2] if len(sys.argv) > 2 else "music.wav"
    save(out, make(secs))
    print("wrote", out)
