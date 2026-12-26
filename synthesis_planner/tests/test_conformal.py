import numpy as np
import pytest

from synthesis_planner.models.conditions.models import QuantileXGB

pytestmark = pytest.mark.gpu


def test_conformal_calibration_restores_nominal_coverage(tmp_path):
    rng = np.random.default_rng(0)

    def draw(n):
        X = rng.normal(size=(n, 4))
        # heavy-tailed noise: plain quantile regression with early stopping tends to under-cover
        return X, X[:, 0] * 2 + rng.standard_t(df=2, size=n)

    Xf, yf = draw(4000)
    Xe, ye = draw(500)
    Xc, yc = draw(1000)
    Xt, yt = draw(20000)
    m = QuantileXGB(n_estimators=300).fit(Xf, yf, Xe, ye)
    info = m.calibrate(Xc, yc, alpha=0.2)
    q, _ = m.predict(Xt)
    cov = np.mean((yt >= q[:, 0]) & (yt <= q[:, 2]))
    assert 0.77 <= cov <= 0.85, (cov, info)
    m.save(tmp_path / "m.json")
    r = QuantileXGB.load(tmp_path / "m.json")
    np.testing.assert_allclose(r.predict(Xt[:50])[0], q[:50], rtol=1e-6)
    with pytest.raises(ValueError):
        m.calibrate(Xc[:3], yc[:3], alpha=0.2)
