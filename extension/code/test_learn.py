import numpy as np
from learn import representations, outer, choose


def test():
    r = np.random.default_rng(74946)
    d = r.integers(0, 4, size=(144, 4, 5)) / 3
    f = np.arange(len(d)) % 6
    v = representations(d)
    p = np.array([r.permutation(5) for _ in d])
    w = representations(np.take_along_axis(d, p[:, None, :], axis=-1))
    assert np.array_equal(v[0], w[0]) and not np.array_equal(v[1], w[1])
    y = d.mean(1)
    y2 = y.copy()
    y2[f == 2] = 1 - y2[f == 2]
    i, a, b, _ = outer(v, f, 2, y[f != 2])
    j, c, e, _ = outer(v, f, 2, y2[f != 2])
    assert a == c and all(np.allclose(b[k], e[k]) for k in b)
    assert np.all(f[i] == 2)

    assert np.allclose(y[i][np.arange(len(i)), choose(b["named"])], y[i].max(1))
    assert y[i][np.arange(len(i)), choose(b["vote"])].mean() > y[i].mean()
    _, s, o, _ = outer(v, f, 0, np.zeros_like(y[f != 0]))
    assert s["named"] == s["anonymous"] == "global" and not choose(o["named"]).any()
    assert np.array_equal(choose(v[2]), choose(d.mean(1)))
    print(
        "Column invariance, name sensitivity, exclusion, copied donor, zero and tie checks passed."
    )


if __name__ == "__main__":
    test()
