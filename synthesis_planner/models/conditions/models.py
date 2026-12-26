"""Process-condition experts.

* ``QuantileXGB``: gradient-boosted multi-quantile regression (q = 0.1, 0.5, 0.9) on GPU, with
  monotone rearrangement of crossing quantiles (Chernozhukov et al., 2010).
* ``AtmosphereXGB``: multi-class atmosphere classifier on GPU.
* ``MDNRegressor``: neural mixture-density network (Gaussian mixture) on GPU, giving a full
  predictive distribution; missing features are passed with explicit indicators.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from torch import nn

from synthesis_planner.hardware import require_cuda

QUANTILES = (0.1, 0.5, 0.9)


class QuantileXGB:
    def __init__(self, n_estimators: int = 3000, max_depth: int = 8, learning_rate: float = 0.03, seed: int = 0):
        require_cuda()
        self.params = dict(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES), device="cuda",
                           tree_method="hist", n_estimators=n_estimators, max_depth=max_depth,
                           learning_rate=learning_rate, subsample=0.8, colsample_bytree=0.6,
                           early_stopping_rounds=100, random_state=seed)
        self.model = xgb.XGBRegressor(**self.params)

    def fit(self, X, y, Xv, yv):
        self.model.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
        return self

    conformal: dict | None = None

    def predict_raw(self, X) -> tuple[np.ndarray, float]:
        q = np.asarray(self.model.predict(X)).reshape(len(X), len(QUANTILES))
        crossing = float(np.mean(np.any(np.diff(q, axis=1) < 0, axis=1)))
        return np.sort(q, axis=1), crossing

    def predict(self, X) -> tuple[np.ndarray, float]:
        """Quantiles (q10, q50, q90); the outer pair is conformally widened when calibrated."""
        q, crossing = self.predict_raw(X)
        if self.conformal is not None:
            q = q.copy()
            q[:, 0] -= self.conformal["offset"]
            q[:, -1] += self.conformal["offset"]
        return q, crossing

    def calibrate(self, X, y, alpha: float = 0.2) -> dict:
        """Split-conformal quantile regression (Romano et al., 2019) for the (q10, q90) interval:
        offset = the ceil((n+1)(1-alpha))/n empirical quantile of max(q10 - y, y - q90) on data
        used neither for fitting nor for early stopping."""
        q, _ = self.predict_raw(X)
        scores = np.maximum(q[:, 0] - y, y - q[:, -1])
        n = len(scores)
        if n < 1 / alpha:
            raise ValueError(f"{n} calibration points cannot certify {1 - alpha:.0%} coverage")
        level = min(1.0, math.ceil((n + 1) * (1 - alpha)) / n)
        self.conformal = {"offset": float(np.quantile(scores, level, method="higher")), "alpha": alpha,
                          "n_calibration": n, "raw_calibration_coverage": float(np.mean(scores <= 0))}
        return self.conformal

    def save(self, path: Path):
        self.model.save_model(path)
        sidecar = path.with_suffix(".conformal.json")
        if self.conformal is not None:
            sidecar.write_text(json.dumps(self.conformal, indent=2), encoding="utf-8")
        elif sidecar.exists():
            sidecar.unlink()

    @classmethod
    def load(cls, path: Path) -> "QuantileXGB":
        obj = cls.__new__(cls)
        require_cuda()
        obj.model = xgb.XGBRegressor()
        obj.model.load_model(path)
        obj.model.set_params(device="cuda")
        sidecar = path.with_suffix(".conformal.json")
        obj.conformal = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else None
        return obj


class AtmosphereXGB:
    def __init__(self, classes: list[str], seed: int = 0):
        require_cuda()
        self.classes = classes
        self.model = xgb.XGBClassifier(objective="multi:softprob", device="cuda", tree_method="hist",
                                       n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8,
                                       colsample_bytree=0.6, early_stopping_rounds=100, random_state=seed)

    def fit(self, X, y, Xv, yv):
        self.model.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)


@dataclass
class MDNConfig:
    hidden: int = 256
    n_components: int = 5
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 300
    batch_size: int = 1024
    patience: int = 30
    seed: int = 0


class _MDN(nn.Module):
    def __init__(self, n_in, cfg: MDNConfig):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout),
                                  nn.Linear(cfg.hidden, cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout))
        self.out = nn.Linear(cfg.hidden, 3 * cfg.n_components)
        self.K = cfg.n_components

    def forward(self, x):
        h = self.out(self.body(x))
        logit, mu, log_sigma = h.split(self.K, dim=1)
        return torch.log_softmax(logit, 1), mu, log_sigma.clamp(-7, 5)


def _mdn_nll(logpi, mu, log_sigma, y):
    z = (y.unsqueeze(1) - mu) / log_sigma.exp()
    comp = -0.5 * z ** 2 - log_sigma - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(logpi + comp, dim=1)


class MDNRegressor:
    def __init__(self, cfg: MDNConfig | None = None):
        self.cfg = cfg or MDNConfig()
        self.device = require_cuda()

    def _prep(self, X):
        miss = np.isnan(X).astype(np.float32)
        Z = np.nan_to_num((X - self.mean) / self.std, nan=0.0)
        return torch.tensor(np.hstack([Z, miss[:, self.miss_cols]]), dtype=torch.float32, device=self.device)

    def fit(self, X, y, Xv, yv):
        torch.manual_seed(self.cfg.seed)
        self.mean = np.nanmean(X, 0); self.std = np.nanstd(X, 0)
        self.mean[~np.isfinite(self.mean)] = 0; self.std[~np.isfinite(self.std) | (self.std < 1e-8)] = 1
        self.miss_cols = np.where(np.isnan(X).any(0))[0]
        self.y_mu, self.y_sd = float(np.mean(y)), float(np.std(y))
        xt, xv = self._prep(X), self._prep(Xv)
        yt = torch.tensor((y - self.y_mu) / self.y_sd, dtype=torch.float32, device=self.device)
        yvv = torch.tensor((yv - self.y_mu) / self.y_sd, dtype=torch.float32, device=self.device)
        self.net = _MDN(xt.shape[1], self.cfg).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        best, best_state, bad, self.history = math.inf, None, 0, []
        for ep in range(self.cfg.epochs):
            self.net.train()
            perm = torch.randperm(len(xt), device=self.device)
            for i in range(0, len(perm), self.cfg.batch_size):
                b = perm[i:i + self.cfg.batch_size]
                opt.zero_grad(set_to_none=True)
                _mdn_nll(*self.net(xt[b]), yt[b]).mean().backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vl = float(_mdn_nll(*self.net(xv), yvv).mean())
            self.history.append({"epoch": ep + 1, "val_nll_std_units": vl})
            if vl < best - 1e-4:
                best, bad = vl, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.cfg.patience:
                    break
        self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def distribution(self, X):
        self.net.eval()
        logpi, mu, ls = self.net(self._prep(X))
        return logpi.exp().cpu().numpy(), mu.cpu().numpy() * self.y_sd + self.y_mu, ls.exp().cpu().numpy() * self.y_sd

    def nll(self, X, y) -> np.ndarray:
        pi, mu, sd = self.distribution(X)
        z = (y[:, None] - mu) / sd
        dens = (pi * np.exp(-0.5 * z ** 2) / (sd * math.sqrt(2 * math.pi))).sum(1)
        return -np.log(np.maximum(dens, 1e-300))

    def quantiles(self, X, qs=QUANTILES) -> np.ndarray:
        """Mixture quantiles by bisection on the mixture CDF (exact up to tolerance)."""
        from scipy.special import ndtr
        pi, mu, sd = self.distribution(X)
        lo = (mu - 10 * sd).min(1); hi = (mu + 10 * sd).max(1)
        out = np.zeros((len(X), len(qs)))
        for j, q in enumerate(qs):
            a, b = lo.copy(), hi.copy()
            for _ in range(60):
                m = 0.5 * (a + b)
                cdf = (pi * ndtr((m[:, None] - mu) / sd)).sum(1)
                a = np.where(cdf < q, m, a); b = np.where(cdf >= q, m, b)
            out[:, j] = 0.5 * (a + b)
        return out

    def save(self, d: Path):
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": self.net.state_dict(), "cfg": asdict(self.cfg), "mean": self.mean, "std": self.std,
                    "miss_cols": self.miss_cols, "y_mu": self.y_mu, "y_sd": self.y_sd, "n_in": self.net.body[0].in_features},
                   d / "mdn.pt")
        (d / "mdn_history.json").write_text(json.dumps(self.history), encoding="utf-8")

    @classmethod
    def load(cls, d: Path) -> "MDNRegressor":
        ck = torch.load(d / "mdn.pt", map_location="cpu", weights_only=False)
        obj = cls(MDNConfig(**ck["cfg"]))
        obj.mean, obj.std, obj.miss_cols, obj.y_mu, obj.y_sd = ck["mean"], ck["std"], ck["miss_cols"], ck["y_mu"], ck["y_sd"]
        obj.net = _MDN(ck["n_in"], obj.cfg).to(obj.device)
        obj.net.load_state_dict(ck["state_dict"])
        return obj
