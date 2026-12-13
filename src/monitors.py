"""Label-free and oracle monitors used in the record-heat study.

Every monitor takes a stream (one row per hour) and returns the index of its first
alarm, or None. Parameters follow PREREGISTRATION.md.
"""
import numpy as np
from scipy import stats


# ---------------------------------------------------------------- confidence bounds
def pm_eb_lower(x, alpha):
    """Running lower confidence sequence for the mean of [0,1] data.

    Predictably-mixed empirical-Bernstein (Waudby-Smith & Ramdas, 2023, Thm 2),
    one-sided, as used by Podkopaev & Ramdas (2022) and Amoukou et al. (2024).
    Returns an array L with L[t] valid for the running mean of x[:t+1].
    """
    x = np.asarray(x, float)
    n = len(x)
    t = np.arange(1, n + 1)
    mu_hat = (0.5 + np.cumsum(x)) / (t + 1)              # mu_hat_t
    mu_prev = np.concatenate([[0.5], mu_hat[:-1]])         # mu_hat_{t-1}
    sq = (x - mu_hat) ** 2
    sig2 = (0.25 + np.cumsum(sq)) / (t + 1)               # sigma^2_t
    sig2_prev = np.concatenate([[0.25], sig2[:-1]])
    lam = np.minimum(np.sqrt(2 * np.log(1 / alpha) / (sig2_prev * t * np.log(1 + t))), 0.5)
    v = 4 * (x - mu_prev) ** 2
    psi = (-np.log(1 - lam) - lam) / 4
    s_lam = np.cumsum(lam)
    centre = np.cumsum(lam * x) / s_lam
    width = (np.log(1 / alpha) + np.cumsum(v * psi)) / s_lam
    return centre - width


def hoeffding_width(n, alpha):
    """Fixed-n Hoeffding half-width as written in Amoukou et al. App. B."""
    return np.sqrt(np.log(2 / alpha) / (2 * n))


def first_true(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if idx.size else None


# ---------------------------------------------------------------- simple monitors
def range_check(temp, record):
    """Alarm at the first hour hotter than the training record."""
    return first_true(np.asarray(temp) > record)


def ks_window(stream, reference, window=168, p_alarm=1e-3, step=1):
    """Two-sample KS on a sliding window of the stream vs the training reference."""
    s = np.asarray(stream, float)
    for end in range(window, len(s) + 1, step):
        if stats.ks_2samp(s[end - window:end], reference).pvalue < p_alarm:
            return end - 1
    return None


# ---------------------------------------------------------------- Amoukou et al. (2024)
def calibrate_selector(err_cal, rhat_cal, fdp_max=0.2):
    """Grid search of (p, p_hat) maximising selector power with FDP < fdp_max (their Eq. 9)."""
    best = None
    for p in np.arange(0.50, 0.951, 0.05):
        q = np.quantile(err_cal, p)
        high = err_cal > q
        if high.sum() == 0:
            continue
        for ph in np.arange(0.1, 0.91, 0.1):
            qh = np.quantile(rhat_cal, ph)
            sel = rhat_cal > qh
            if sel.sum() == 0:
                continue
            power = (sel & high).sum() / high.sum()
            fdp = (sel & ~high).sum() / sel.sum()
            if fdp < fdp_max and (best is None or power > best["power"]):
                best = dict(p=p, q=q, p_hat=ph, q_hat=qh, power=power, fdp=fdp)
    return best


class AmoukouQuantileDetector:
    """Second test (their Eq. 24): alarm when L_q > U2_q + eps_tol."""

    def __init__(self, alpha_source=0.025, alpha_prod=0.025, eps_tol=0.0, fdp_max=0.2):
        self.a_src, self.a1, self.a2 = alpha_source, alpha_prod / 2, alpha_prod / 2
        self.eps, self.fdp_max = eps_tol, fdp_max

    def fit(self, err_cal, rhat_cal):
        self.cal = calibrate_selector(np.asarray(err_cal), np.asarray(rhat_cal), self.fdp_max)
        if self.cal is None:
            raise ValueError("no (p, p_hat) pair reaches the FDP limit")
        sel = np.asarray(rhat_cal) > self.cal["q_hat"]
        high = np.asarray(err_cal) > self.cal["q"]
        n = len(sel)
        self.fd_src = np.mean(sel & ~high)                       # P0(S=1, E<=q)
        self.u2 = np.mean(sel & high) + hoeffding_width(n, self.a_src)
        self.wn = hoeffding_width(n, self.a2)
        return self

    def lower_bound(self, rhat_stream):
        s = (np.asarray(rhat_stream) > self.cal["q_hat"]).astype(float)
        return pm_eb_lower(s, self.a1) - self.fd_src - self.wn

    def first_alarm(self, rhat_stream):
        return first_true(self.lower_bound(rhat_stream) > self.u2 + self.eps)


# ---------------------------------------------------------------- oracle (Podkopaev & Ramdas 2022)
class OracleQuantileDetector:
    """Same risk (P(E > q)) tracked with true production errors."""

    def __init__(self, q, err_src, alpha_source=0.025, alpha_prod=0.025, eps_tol=0.0):
        self.q, self.eps, self.a_prod = q, eps_tol, alpha_prod
        e = np.asarray(err_src)
        self.u = np.mean(e > q) + hoeffding_width(len(e), alpha_source)

    def first_alarm(self, err_stream):
        x = (np.asarray(err_stream) > self.q).astype(float)
        return first_true(pm_eb_lower(x, self.a_prod) > self.u + self.eps)
