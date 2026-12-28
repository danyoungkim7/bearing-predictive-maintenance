import numpy as np

from scripts import envelope_check as ec


def test_fault_frequencies():
    f = ec.fault_freqs(1)
    np.testing.assert_allclose([f['외륜'], f['내륜'], f['볼']], [168.3, 221.7, 215.3], atol=0.1)


def _waves(n=260, onset=130, amp=2.0, seed=0):
    """잡음 + onset부터 외륜 결함 주기의 작은 충격(4kHz 공진)."""
    rng = np.random.default_rng(seed)
    t = np.arange(ec.N) / ec.FS
    X = rng.normal(0, 1, (n, 2, ec.N))
    f = ec.fault_freqs(1)['외륜']
    for i in range(onset, n):
        ph = (t + rng.uniform(0, 1 / f)) % (1 / f)
        X[i] += amp * np.exp(-ph * 800) * np.sin(2 * np.pi * 4000 * ph)
    return X.astype(np.float32)


def test_small_impacts_show_in_envelope_but_hardly_in_rms():
    X = _waves()
    kurt, spec = ec.wave_features(X)
    z = ec.normalize(ec.fault_ratio(spec[:, :, 0].astype(np.float16), 1))
    rms = ec.normalize(np.sqrt((X ** 2).mean(-1)))
    assert np.median(z[200:]) > np.log(3)
    assert np.median(rms[200:]) < np.log(1.2)
    assert abs(np.median(z[60:120])) < np.log(1.3)


def test_signals_use_only_past():
    _, spec = ec.wave_features(_waves(150, 130))
    a = ec.normalize(ec.fault_ratio(spec[:, :, 0], 1))
    b = ec.normalize(ec.fault_ratio(spec[:130, :, 0], 1))
    np.testing.assert_allclose(a[:130], b)


def test_judge_flags_only_the_bearing_that_changes():
    rng = np.random.default_rng(1)
    z = {f'b{i}': rng.normal(0, 0.1, 1500) for i in range(8)}
    z['b0'][-150:] += 1
    r = {x['bearing']: x['hit_10-20'] for x in ec.judge(z, ec.PERIODS)}
    assert r['b0'] and sum(r.values()) <= 2
