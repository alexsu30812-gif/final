"""Physical and bounded-estimator checks for the real-audio pilot feature recipe."""

import json
import numpy as np

from audio_features import (SR, FEATURE_RECIPE, artifact_features, bandlimit,
                            chroma_cosine_distance, centroid_delta_norm,
                            estimate_grid, low_features, render_sides, rms_jump_db)


def must_raise(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{function.__name__} accepted invalid input")


def pulse_music(seconds=8.0, offset=0.0):
    """A quiet harmonic tone and deterministic, half-second decaying pulses."""
    times = np.arange(int(round(seconds * SR))) / SR
    y = 0.015 * np.sin(2 * np.pi * 220 * times)
    pulse_length = int(0.08 * SR)
    pulse_t = np.arange(pulse_length) / SR
    pulse = 0.7 * np.exp(-pulse_t * 75) * np.cos(2 * np.pi * 1200 * pulse_t)
    for instant in np.arange(0.5 + offset, seconds - 0.1, 0.5):
        start = int(round(instant * SR))
        stop = min(start + pulse_length, len(y))
        if start >= 0:
            y[start:stop] += pulse[:stop-start]
    return y.astype(np.float32)


def run_checks():
    time = np.arange(SR * 4) / SR
    tone = (0.2 * np.sin(2 * np.pi * 440 * time)).astype(np.float32)
    assert abs(rms_jump_db(tone, tone)) < 1e-7
    assert abs(rms_jump_db(tone, tone * 2) - 6.020599913) < 1e-6
    assert abs(centroid_delta_norm(tone, tone)) < 1e-7
    same_chroma = chroma_cosine_distance(tone, tone, 0.5, 0.5)
    assert np.isfinite(same_chroma) and 0 <= same_chroma <= 1 and same_chroma < 1e-6
    other_tone = (0.2 * np.sin(2 * np.pi * 523.251 * time)).astype(np.float32)
    different_chroma = chroma_cosine_distance(tone, other_tone, 0.5, 0.5)
    assert np.isfinite(different_chroma) and 0 <= different_chroma <= 1
    assert different_chroma > same_chroma + 0.05

    tone_before, other_before = tone.copy(), other_tone.copy()
    left, right = render_sides(tone, other_tone)
    fade = int(round(0.025 * SR))
    assert len(left) == len(tone) and len(right) == len(other_tone)
    assert left[-1] == 0 and right[0] == 0
    np.testing.assert_array_equal(left[:-fade], tone[:-fade])
    np.testing.assert_array_equal(right[fade:], other_tone[fade:])
    np.testing.assert_array_equal(tone, tone_before)
    np.testing.assert_array_equal(other_tone, other_before)
    # A constant makes the renderer's envelope directly observable.
    flat_l, flat_r = render_sides(np.ones(SR), np.ones(SR))
    assert np.all(np.diff(flat_l[-fade:]) <= 1e-7)
    assert np.all(np.diff(flat_r[:fade]) >= -1e-7)
    assert flat_l[-fade] == 1 and flat_r[fade-1] == 1
    artifacts = artifact_features(left, right)
    assert artifacts.shape == (3,) and np.isfinite(artifacts).all()
    assert artifacts[0] == 0 and artifacts[1] >= 0
    assert abs(artifacts[2] - 2 / (int(0.020 * SR))) < 1e-10

    mixed = tone + (0.1 * np.sin(2 * np.pi * 9000 * time)).astype(np.float32)
    filtered = bandlimit(mixed)
    assert len(filtered) == len(mixed) and np.isfinite(filtered).all()
    np.testing.assert_allclose(np.sqrt(np.mean(filtered.astype(float)**2)),
                               np.sqrt(np.mean(mixed.astype(float)**2)), rtol=1e-7)
    # Zero-phase filtering must leave an isolated impulse at its original sample.
    impulse = np.zeros(SR, dtype=np.float32)
    impulse[SR // 2] = 1
    assert np.argmax(np.abs(bandlimit(impulse))) == SR // 2
    frequencies = np.fft.rfftfreq(len(filtered), d=1/SR)
    high_bin = int(np.argmin(np.abs(frequencies - 9000)))
    assert abs(np.fft.rfft(filtered)[high_bin]) < abs(np.fft.rfft(mixed)[high_bin]) * 0.8

    pulses = pulse_music()
    grid = estimate_grid(pulses)
    assert grid["n_beats"] >= 4 and 0.28 <= grid["period"] <= 1.2
    assert grid["regularity_mad"] <= 0.12
    json.dumps(grid, allow_nan=False)
    pulse_l, pulse_r = render_sides(pulses[-SR*4:], pulses[:SR*4])
    low, details = low_features(pulse_l, pulse_r, pulses, pulses)
    assert low.shape == (6,) and low.dtype == np.float32 and np.isfinite(low).all()
    assert 0 <= low[3] <= 0.5 and 0 <= low[5] <= 1
    assert details["recipe"] == FEATURE_RECIPE
    assert details["flux_frames"]["right_frame"] == details["flux_frames"]["left_frame"] + 1
    assert details["flux_frames"]["left_center_seconds"] < len(pulse_l)/SR
    assert details["flux_frames"]["right_center_seconds"] >= len(pulse_l)/SR
    json.dumps(details, allow_nan=False)

    silence = np.zeros(SR * 8, dtype=np.float32)
    must_raise(estimate_grid, silence)
    must_raise(low_features, pulse_l, pulse_r, silence, pulses)
    must_raise(low_features, pulse_l, pulse_r, pulses[:SR], pulses)
    must_raise(rms_jump_db, tone, np.zeros_like(tone))
    must_raise(chroma_cosine_distance, tone, np.zeros_like(tone), 0.5, 0.5)
    must_raise(bandlimit, silence)
    must_raise(render_sides, tone[:10], tone[:10])
    must_raise(estimate_grid, np.array([np.nan] * 2048))
    must_raise(estimate_grid, np.ones((2, SR)))
    must_raise(estimate_grid, pulses, sr=22050)
    must_raise(artifact_features, [np.inf] * 1000, tone)
    return {"status": "passed", "recipe": FEATURE_RECIPE,
            "checks": ["physical_rms_ratio", "centroid_and_chroma", "fade_length_endpoints",
                       "artifact_windows", "bandlimit_rms_and_timing", "synthetic_grid_and_low6",
                       "json_details", "invalid_and_missing_rejection"],
            "pulse_grid": grid, "pulse_low": low.tolist()}


if __name__ == "__main__":
    print(json.dumps(run_checks(), indent=2, allow_nan=False))
