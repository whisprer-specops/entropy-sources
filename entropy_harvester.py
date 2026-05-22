"""
entropy_harvester.py — Creative TRNG seed generation from unusual sources.

Pulls raw entropy from physical noise sources your computer already exposes:
  * Camera sensor noise (the "Cloudflare lava lamp" trick — lens cap on works)
  * Microphone preamp thermal noise (line-in with nothing plugged in)
  * CPU temperature jitter (sub-millidegree thermal fluctuation)
  * Execution timing jitter (the jitterentropy / HAVEGE trick — works anywhere)

Conditions through BLAKE3 (or BLAKE2b fallback) for cryptographically uniform
output. Includes a NIST SP 800-90B Most-Common-Value min-entropy estimator so
you can see what each source is actually producing.

Usage:
    from entropy_harvester import harvest
    seed = harvest(source='camera', output_bytes=32)   # lava-lamp style
    seed = harvest(source='all',    output_bytes=64)   # combine everything

Notes:
    Output is XORed with os.urandom() as a safety net so this can never be
    *worse* than the kernel CSPRNG. For real cryptographic use, prefer
    os.urandom / getrandom(2) directly — this script is for fun, for seeding
    simulations / generative art / ARGs, or for feeding *into* the kernel
    pool on Linux via RNDADDENTROPY (see feed_kernel_pool() at the bottom).
"""

import os
import time
import math
import struct
import hashlib
from collections import Counter
from typing import Optional

# Prefer BLAKE3 (Wofl uses it elsewhere); fall back to BLAKE2b which is in stdlib.
try:
    import blake3
    def _H(data: bytes, n: int = 64) -> bytes:
        return blake3.blake3(data).digest(length=n)
except ImportError:
    def _H(data: bytes, n: int = 64) -> bytes:
        # BLAKE2b max digest is 64; for longer outputs we use counter mode below.
        return hashlib.blake2b(data, digest_size=min(n, 64)).digest()


# ─── min-entropy estimation ──────────────────────────────────────────────────

def min_entropy_mcv(data: bytes) -> float:
    """
    NIST SP 800-90B §6.3.1 Most Common Value estimator.

    H_min = -log2(p_max) where p_max is the relative frequency of the most
    common byte value. Conservative (pessimistic), which is what you want —
    tells you the worst-case bits-per-byte an adversary can't predict.

    Returns: bits of min-entropy per byte, in [0.0, 8.0].
    """
    if not data:
        return 0.0
    p_max = max(Counter(data).values()) / len(data)
    return -math.log2(p_max)


# ─── source 1: camera sensor noise (the lava-lamp analog) ────────────────────

def harvest_camera(frames: int = 30, device_index: int = 0) -> bytes:
    """
    The actual mechanism behind Cloudflare's lava lamp wall.

    CMOS image sensors produce thermal noise + dark current shot noise in the
    low bits of every pixel. With lens cap on you get pure sensor noise; with
    lens cap off you also get scene noise from air currents, lighting flicker,
    quantum shot noise in incoming photons. Both work.

    Trick: XOR consecutive frames to cancel static scene content + fixed-
    pattern noise (which is somewhat predictable), leaving only the per-frame
    stochastic noise. Then extract the LSB of each pixel.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        raise RuntimeError("camera source needs: pip install opencv-python numpy")

    cap = cv2.VideoCapture(device_index)
    if not cap.isOpened():
        raise RuntimeError(f"could not open camera {device_index}")

    try:
        # Discard a few frames — let auto-exposure / white balance settle.
        for _ in range(5):
            cap.read()

        prev = None
        bits = bytearray()
        captured = 0
        while captured < frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if prev is not None:
                diff = np.bitwise_xor(frame, prev)
                lsbs = (diff & 1).flatten().astype(np.uint8)
                bits.extend(np.packbits(lsbs).tobytes())
                captured += 1
            prev = frame
        return bytes(bits)
    finally:
        cap.release()


# ─── source 2: microphone preamp thermal noise ───────────────────────────────

def harvest_microphone(duration_sec: float = 2.0, sample_rate: int = 48000) -> bytes:
    """
    Johnson-Nyquist noise in the audio frontend.

    With nothing plugged into line-in, or with the internal mic in a quiet
    room, the dominant signal is thermal noise in the preamp and quantisation
    noise in the ADC. The low nibble of each 16-bit sample is essentially pure
    noise; the high bits contain real signal (mains hum, room tone) which is
    too predictable to use without further whitening.
    """
    try:
        import sounddevice as sd
        import numpy as np
    except ImportError:
        raise RuntimeError("mic source needs: pip install sounddevice numpy")

    n = int(duration_sec * sample_rate)
    audio = sd.rec(n, samplerate=sample_rate, channels=1, dtype='int16')
    sd.wait()
    low4 = (audio.flatten() & 0x0F).astype(np.uint8)
    if len(low4) % 2:                       # ensure even count for packing
        low4 = low4[:-1]
    return ((low4[::2] << 4) | low4[1::2]).tobytes()


# ─── source 3: temperature sensor jitter ─────────────────────────────────────

def harvest_temperature(samples: int = 4096, interval_sec: float = 0.001) -> bytes:
    """
    CPU / mainboard / drive temperature sensors fluctuate by sub-millidegree
    amounts even on idle systems — sensor ADC noise + actual thermal noise
    in the silicon + ambient air movement. Low bandwidth, but genuinely
    physical and independent of every other source.

    We pack the IEEE 754 float64 representation directly; the LSBs are noise.
    """
    try:
        import psutil
    except ImportError:
        raise RuntimeError("temperature source needs: pip install psutil")
    if not hasattr(psutil, 'sensors_temperatures'):
        raise RuntimeError("temperature sensors not exposed on this OS (Windows: try LibreHardwareMonitor)")

    out = bytearray()
    for _ in range(samples):
        temps = psutil.sensors_temperatures()
        if not temps:
            raise RuntimeError("no temperature sensors visible (common on Windows)")
        for entries in temps.values():
            for e in entries:
                out.extend(struct.pack('<d', e.current))
        time.sleep(interval_sec)
    return bytes(out)


# ─── source 4: execution timing jitter (works everywhere, no hardware) ───────

def harvest_timing_jitter(samples: int = 100_000) -> bytes:
    """
    Repeatedly measure a constant-ish operation with a nanosecond timer.
    Low bits of each measurement vary due to cache state, branch predictor,
    DRAM refresh, SMT contention, frequency scaling, interrupts.

    None of those are individually secret, but their combination is genuinely
    unpredictable — this is the principle behind Linux's
    add_interrupt_randomness() and the jitterentropy / HAVEGE userspace
    daemons. Works on any machine, including headless servers with no camera
    or mic — which makes it the right choice for the Mars NUC.
    """
    out = bytearray(samples)
    junk = bytearray(1 << 20)               # 1 MiB — bigger than L2 on most CPUs
    perf = time.perf_counter_ns
    for i in range(samples):
        off = (i * 16411) & 0xFFFFF         # prime stride → cache-unfriendly
        t0 = perf()
        junk[off] = (junk[off] + 1) & 0xFF
        _ = sum(junk[off:off + 64])
        t1 = perf()
        out[i] = (t1 - t0) & 0xFF
    return bytes(out)


# ─── conditioning (cryptographic randomness extractor) ───────────────────────

def whiten(raw: bytes, output_len: int = 32) -> bytes:
    """
    Squeeze the min-entropy of `raw` into a uniform output via cryptographic
    hash. Provided the raw input has ≥ output_len * 8 bits of min-entropy,
    the output is computationally indistinguishable from uniform (leftover
    hash lemma).
    """
    if output_len <= 64:
        return _H(raw, output_len)[:output_len]
    out = bytearray()
    ctr = 0
    while len(out) < output_len:
        out.extend(_H(raw + ctr.to_bytes(8, 'little'), 64))
        ctr += 1
    return bytes(out[:output_len])


# ─── high-level interface ────────────────────────────────────────────────────

_SOURCES = {
    'camera':      harvest_camera,
    'mic':         harvest_microphone,
    'temperature': harvest_temperature,
    'timing':      harvest_timing_jitter,
}

def harvest(source: str = 'auto', output_bytes: int = 32, verbose: bool = False) -> bytes:
    """
    source: 'camera' | 'mic' | 'temperature' | 'timing' | 'auto' | 'all'

    'auto' tries each source in turn and uses the first that works.
    'all'  combines every available source (recommended for production).

    Output is *always* XOR-mixed with os.urandom() as a safety net so this
    function is never weaker than the kernel CSPRNG, even if every physical
    source is broken or you only got a few bytes of real entropy.
    """
    if source in _SOURCES:
        order = [source]
    elif source in ('auto', 'all'):
        order = ['camera', 'mic', 'temperature', 'timing']
    else:
        raise ValueError(f"unknown source: {source!r}")

    collected = []
    for name in order:
        try:
            raw = _SOURCES[name]()
            h = min_entropy_mcv(raw)
            collected.append((name, raw, h))
            if verbose:
                print(f"  {name:12s}  {len(raw):>10,d} bytes  "
                      f"H_min ≈ {h:.3f} bits/byte  "
                      f"(≈ {int(len(raw) * h / 8):,d} bytes of true entropy)")
            if source == 'auto':
                break
        except Exception as e:
            if verbose:
                print(f"  {name:12s}  unavailable: {e}")

    if not collected:
        raise RuntimeError("no physical entropy sources available")

    pool = b''.join(raw for _, raw, _ in collected)
    physical_seed = whiten(pool, output_bytes)
    kernel_seed   = os.urandom(output_bytes)            # safety net
    return bytes(a ^ b for a, b in zip(physical_seed, kernel_seed))


# ─── optional: feed harvested entropy back into the Linux kernel pool ────────

def feed_kernel_pool(raw: bytes, claimed_entropy_bits: Optional[int] = None) -> None:
    """
    Linux only. Pushes raw entropy into /dev/random via the RNDADDENTROPY
    ioctl, crediting it with `claimed_entropy_bits` bits of entropy. If you
    leave that None, we credit a conservative estimate from the MCV bound.

    Requires CAP_SYS_ADMIN (i.e. root). The proper production way to do this
    is to run `rngd -r /dev/your_hwrng` but this lets you wire up arbitrary
    Python sources like the webcam without writing a kernel module.
    """
    import fcntl
    RNDADDENTROPY = 0x40085203
    if claimed_entropy_bits is None:
        # Credit only half the MCV estimate — paranoid but safe.
        claimed_entropy_bits = int(len(raw) * min_entropy_mcv(raw) / 2)
    buf = struct.pack(f"ii{len(raw)}s", claimed_entropy_bits, len(raw), raw)
    with open('/dev/random', 'wb') as f:
        fcntl.ioctl(f, RNDADDENTROPY, buf)


# ─── demo ────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("entropy_harvester — creative TRNG seed generation")
    print("=" * 56)
    print("\nProbing physical sources on this machine:\n")
    seed = harvest(source='all', output_bytes=32, verbose=True)
    print(f"\nFinal 32-byte seed: {seed.hex()}")
    print("\nNote: per-source H_min above is *raw* — after BLAKE3 whitening")
    print("the output is uniform regardless. The number tells you how much")
    print("real entropy you'd need to harvest to extract N seed bytes safely.")
