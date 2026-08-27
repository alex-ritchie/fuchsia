"""Output-health tests.

These exist because a 30-minute soak passed every transport metric -- zero
xruns, zero underruns -- while the model produced 280 seconds of digital
silence. The audio path was healthy; the content was not. Nothing in the
engine could tell the difference.
"""
import numpy as np
import pytest

from fuchsia.engine.health import SilenceWatchdog, soft_limit


# -- limiter ---------------------------------------------------------------

def test_quiet_material_passes_through_bit_exact():
    x = (np.random.default_rng(0).normal(0, 0.1, (1000, 2))).astype(np.float32)
    x = np.clip(x, -0.69, 0.69)
    before = x.copy()
    assert np.array_equal(soft_limit(x), before)


def test_peaks_are_bounded_by_the_ceiling():
    x = np.linspace(-4, 4, 2001, dtype=np.float32).reshape(-1, 1)
    y = soft_limit(x.copy(), threshold=0.7, ceiling=0.99)
    assert np.abs(y).max() <= 0.99 + 1e-6
    assert np.abs(y).max() > 0.9              # not over-squashed


def test_limiter_is_monotonic_and_continuous():
    """A discontinuity at the knee would be an audible click on every peak."""
    x = np.linspace(0, 3, 4001, dtype=np.float32).reshape(-1, 1)
    y = soft_limit(x.copy()).ravel()
    assert np.all(np.diff(y) >= -1e-7), "limiter is not monotonic"
    assert np.abs(np.diff(y)).max() < 0.01, "discontinuity at the knee"


def test_limiter_preserves_sign():
    x = np.array([[-2.0], [2.0], [-0.3], [0.3]], dtype=np.float32)
    y = soft_limit(x.copy())
    assert np.array_equal(np.sign(y), np.sign(x))


def test_soak_clipping_would_have_been_caught():
    """Reproduces the observed condition: 30 min of material peaking at 1.0."""
    rng = np.random.default_rng(1)
    x = (rng.normal(0, 0.35, (48000, 2))).astype(np.float32)
    x[::997] = 1.6                             # sparse overs, as measured
    assert (np.abs(x) >= 0.999).sum() > 0
    y = soft_limit(x.copy())
    assert (np.abs(y) >= 0.999).sum() == 0


# -- silence watchdog ------------------------------------------------------

def _silence(n=9600): return np.zeros((n, 2), dtype=np.float32)
def _music(n=9600, amp=0.2):
    t = np.arange(n) / 48000
    x = (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    return np.stack([x, x], axis=1)


def test_collapse_is_detected_after_the_timeout_not_before():
    w = SilenceWatchdog(timeout_seconds=6.0)
    fired = [w.observe(_silence(), 0.2) for _ in range(29)]
    assert not any(fired), "tripped before the timeout"
    assert w.observe(_silence(), 0.2) is True
    assert w.collapses == 1


def test_music_never_trips_it():
    w = SilenceWatchdog(timeout_seconds=6.0)
    assert not any(w.observe(_music(), 0.2) for _ in range(500))
    assert w.collapses == 0


def test_a_quiet_passage_does_not_trip_it():
    """'sparse, quiet, single sustained tone' is a real scene in scenes.yaml."""
    w = SilenceWatchdog(timeout_seconds=6.0)
    assert not any(w.observe(_music(amp=0.002), 0.2) for _ in range(200))


def test_a_musical_rest_shorter_than_the_timeout_is_tolerated():
    w = SilenceWatchdog(timeout_seconds=6.0)
    for _ in range(20):                        # 4 s rest
        assert w.observe(_silence(), 0.2) is False
    w.observe(_music(), 0.2)                   # music resumes
    assert w.silent_seconds == 0.0
    for _ in range(20):                        # another 4 s rest
        assert w.observe(_silence(), 0.2) is False
    assert w.collapses == 0


def test_counts_repeated_collapses():
    w = SilenceWatchdog(timeout_seconds=1.0)
    for _ in range(3):
        while not w.observe(_silence(), 0.2):
            pass
        w.observe(_music(), 0.2)
    assert w.collapses == 3


def test_reported_rms_tracks_the_signal():
    w = SilenceWatchdog()
    w.observe(_music(amp=0.5), 0.2)
    loud = w.last_rms
    w.observe(_music(amp=0.05), 0.2)
    assert w.last_rms < loud
    w.observe(_silence(), 0.2)
    assert w.last_rms == 0.0
