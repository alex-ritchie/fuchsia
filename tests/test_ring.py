"""Property tests for the SPSC ring buffer.

The contract we care about: no sample is lost, no sample is duplicated, no
read ever runs past the write head, and the consumer never raises.
"""
import numpy as np
import pytest

from fuchsia.engine.ring import RingBuffer


def _ramp(start, n, ch=2):
    """Frames whose value encodes their absolute index, so we can detect
    loss/duplication/reordering by inspection."""
    idx = np.arange(start, start + n, dtype=np.float32)
    return np.stack([idx] * ch, axis=1)


def test_roundtrip_exact():
    r = RingBuffer(1024)
    w = _ramp(0, 500)
    assert r.write(w) == 500
    out = np.zeros((500, 2), dtype=np.float32)
    assert r.read_into(out) == 500
    assert np.array_equal(out, w)


def test_wraparound_preserves_order():
    r = RingBuffer(100)
    written = 0
    read = 0
    out = np.zeros((37, 2), dtype=np.float32)
    for _ in range(50):
        n = r.write(_ramp(written, 40))
        written += n
        got = r.read_into(out)
        # every frame read must be exactly the next expected index
        assert np.array_equal(out[:got, 0], np.arange(read, read + got, dtype=np.float32))
        read += got
    assert read > 1000  # actually exercised the wrap many times


def test_never_reads_past_write_head():
    r = RingBuffer(256)
    r.write(_ramp(0, 10))
    out = np.zeros((100, 2), dtype=np.float32)
    n = r.read_into(out)
    assert n == 10
    # the remainder must be untouched (caller owns the underrun policy)
    assert np.array_equal(out[10:], np.zeros((90, 2), dtype=np.float32))


def test_short_write_when_full_and_no_corruption():
    r = RingBuffer(64)
    assert r.write(_ramp(0, 64)) == 64
    assert r.space == 0
    assert r.write(_ramp(64, 10)) == 0      # refused, not silently wrapped
    assert r.write_stalls == 1     # parked, not overwritten
    out = np.zeros((64, 2), dtype=np.float32)
    assert r.read_into(out) == 64
    assert np.array_equal(out[:, 0], np.arange(64, dtype=np.float32))


def test_underrun_counts_and_does_not_raise():
    r = RingBuffer(64)
    out = np.zeros((32, 2), dtype=np.float32)
    assert r.read_into(out) == 0
    assert r.underruns == 1
    r.write(_ramp(0, 10))
    assert r.read_into(out) == 10          # partial
    assert r.underruns == 2


@pytest.mark.parametrize("seed", range(20))
def test_randomised_interleaving_loses_nothing(seed):
    rng = np.random.default_rng(seed)
    cap = int(rng.integers(64, 2048))
    r = RingBuffer(cap)
    written = read = 0
    for _ in range(400):
        if rng.random() < 0.5:
            n = int(rng.integers(0, cap // 2))
            written += r.write(_ramp(written, n))
        else:
            n = int(rng.integers(0, cap // 2))
            out = np.zeros((n, 2), dtype=np.float32)
            got = r.read_into(out)
            assert got <= n
            assert np.array_equal(
                out[:got, 0], np.arange(read, read + got, dtype=np.float32)
            ), "frame loss, duplication or reordering"
            read += got
    assert read <= written
    assert r.available == written - read


def test_threaded_producer_consumer_is_lossless():
    """The real concurrency case: two threads, no locks."""
    import threading

    r = RingBuffer(4096)
    total = 200_000
    errors = []

    def producer():
        w = 0
        while w < total:
            n = min(517, total - w)          # deliberately not a divisor
            got = r.write(_ramp(w, n))
            w += got
            if got == 0:
                pass                          # full: spin, mirrors blocking write

    def consumer():
        got_total = 0
        out = np.zeros((389, 2), dtype=np.float32)   # coprime-ish with 517
        while got_total < total:
            n = r.read_into(out)
            if n:
                expect = np.arange(got_total, got_total + n, dtype=np.float32)
                if not np.array_equal(out[:n, 0], expect):
                    errors.append((got_total, out[:n, 0].copy()))
                    return
                got_total += n

    tp = threading.Thread(target=producer)
    tc = threading.Thread(target=consumer)
    tp.start(); tc.start()
    tp.join(timeout=60); tc.join(timeout=60)
    assert not errors, f"ordering violation at frame {errors[0][0]}"
    assert not tp.is_alive() and not tc.is_alive()


def test_clear_discards_without_breaking_cursors():
    r = RingBuffer(128)
    r.write(_ramp(0, 100))
    r.clear()
    assert r.available == 0
    r.write(_ramp(100, 20))
    out = np.zeros((20, 2), dtype=np.float32)
    assert r.read_into(out) == 20
    assert np.array_equal(out[:, 0], np.arange(100, 120, dtype=np.float32))
