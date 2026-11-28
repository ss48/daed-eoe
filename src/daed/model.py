"""Core DAED model: ambulance arrival, survival, drone arrival and expected benefit.

Notation (minutes from 999 call connect)
----------------------------------------
tau_i   spatial component of ambulance arrival at LSOA i:
        60 * rho * d_i / v_amb, with d_i the straight-line distance to the nearest
        ambulance base (ambulance station or emergency department).
X       non-spatial component (call handling, dispatch, vehicle availability,
        travel from wherever the vehicle actually is): X ~ LogNormal(mu, sigma),
        calibrated so the incident-weighted distribution of tau_i + X reproduces
        the EEAST Category 1 mean and 90th centile exactly.
A_i     = tau_i + X + e, time to first shock without a drone (e = crew kerb-to-pads).
S(t)    = S0 exp(-lam t): survival to 30 days when the first shock is at t
        (Basu et al. 2026 form). S0 is calibrated so E[S(A)] = observed 30-day
        survival (OHCAO 2024).
D_ijk   drone time to first shock from hub j to LSOA i in weather hour k:
        dispatch + climb/descent + winch + 60 d_ij / ground speed + retrieve/apply.

Expected survival gained per drone-eligible OHCA at i, from hub j:
    g_ij = p_use * S0 * exp(-lam tau'_i) * mean_k[ F_ijk * H(D_ijk - tau'_i) ]
with tau'_i = tau_i + e, F_ijk = 1 if hour k is flyable and the sortie is
energy-feasible, and
    H(u) = E_X[ (exp(-lam u) - exp(-lam X)) * 1{X > u} ],
a single function of u. It follows from
    S(min(A, D)) - S(A) = S0 (e^{-lam D} - e^{-lam A}) 1{D < A}
by substituting A = tau' + X and u = D - tau'. The drone only helps when it is
faster, and the gain is never negative because the crew still arrives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

KM_LAT = 111.32


def local_km(lonlat: np.ndarray, ref_lat: float = 52.2) -> np.ndarray:
    return np.column_stack([lonlat[:, 0] * KM_LAT * math.cos(math.radians(ref_lat)), lonlat[:, 1] * KM_LAT])


def nearest_distance_km(points: np.ndarray, sites: np.ndarray) -> np.ndarray:
    p, s = local_km(points), local_km(sites)
    out = np.empty(len(p))
    for a in range(0, len(p), 2000):
        d = np.sqrt(((p[a:a + 2000, None, :] - s[None, :, :]) ** 2).sum(-1))
        out[a:a + 2000] = d.min(1)
    return out


# --- ambulance calibration -----------------------------------------------------

_Z90 = 1.2815515655446004


def _erf_vec(x: np.ndarray) -> np.ndarray:
    # Abramowitz-Stegun 7.1.26, |error| < 1.5e-7; avoids a scipy dependency.
    s = np.sign(x)
    x = np.abs(x)
    t = 1 / (1 + 0.3275911 * x)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x)
    return s * y


def mixture_quantile(q: float, tau: np.ndarray, w: np.ndarray, mu: float, sig: float) -> float:
    lo, hi = 0.0, 300.0
    for _ in range(60):
        mid = (lo + hi) / 2
        x = mid - tau
        ok = x > 0
        z = np.where(ok, (np.log(np.where(ok, x, 1.0)) - mu) / sig, -50.0)
        cdf = float((w * np.where(ok, 0.5 * (1 + _erf_vec(z / math.sqrt(2))), 0.0)).sum())
        lo, hi = (mid, hi) if cdf < q else (lo, mid)
    return (lo + hi) / 2


@dataclass(frozen=True)
class AmbulanceFit:
    mu: float
    sigma: float
    mean_check: float
    p90_check: float


def calibrate_ambulance(tau: np.ndarray, w: np.ndarray, mean: float, p90: float) -> AmbulanceFit:
    """Solve (mu, sigma) of X so the incident-weighted mixture of tau_i + X has the
    observed mean (exact, analytic) and 90th centile (bisection on sigma)."""
    w = w / w.sum()
    m_tau = float((w * tau).sum())
    ex = mean - m_tau
    if ex <= 0:
        raise ValueError(f"spatial component ({m_tau:.2f} min) exceeds observed mean {mean}")

    def mu_for(sig: float) -> float:
        return math.log(ex) - sig * sig / 2

    # With the mean of X fixed, its 90th centile exp(ln m + z90 s - s^2/2) rises with s
    # only up to s = z90; beyond that it falls. Search the monotone branch only.
    lo, hi = 0.01, _Z90
    for _ in range(60):
        s = (lo + hi) / 2
        q = mixture_quantile(0.9, tau, w, mu_for(s), s)
        lo, hi = (s, hi) if q < p90 else (lo, s)
    s = (lo + hi) / 2
    mu = mu_for(s)
    q90 = mixture_quantile(0.9, tau, w, mu, s)
    if abs(q90 - p90) > 0.01:
        raise ValueError(f"90th centile {p90} unreachable with mean {mean} and this spatial component "
                         f"(best {q90:.2f}); reduce the spatial share")
    return AmbulanceFit(mu, s, m_tau + math.exp(mu + s * s / 2), q90)


# --- survival ------------------------------------------------------------------

def lognormal_nodes(mu: float, sig: float, n: int = 400) -> np.ndarray:
    """Equal-probability quantile nodes of LogNormal(mu, sig), for quadrature."""
    p = (np.arange(n) + 0.5) / n
    # inverse normal CDF via bisection on the vectorised erf (n is small)
    lo, hi = np.full(n, -10.0), np.full(n, 10.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        c = 0.5 * (1 + _erf_vec(mid / math.sqrt(2)))
        lo, hi = np.where(c < p, mid, lo), np.where(c < p, hi, mid)
    return np.exp(mu + sig * (lo + hi) / 2)


def calibrate_s0(tau_p: np.ndarray, w: np.ndarray, lam: float, x_nodes: np.ndarray, target: float) -> float:
    """S0 such that the incident-weighted E[S0 exp(-lam (tau' + X))] = target."""
    w = w / w.sum()
    e = float((w * np.exp(-lam * tau_p)).sum()) * float(np.exp(-lam * x_nodes).mean())
    return target / e


@dataclass(frozen=True)
class HTable:
    u: np.ndarray
    h: np.ndarray

    def __call__(self, u: np.ndarray) -> np.ndarray:
        return np.interp(u, self.u, self.h, left=self.h[0], right=0.0)


def h_table(lam: float, x_nodes: np.ndarray, u_min: float = -40.0, u_max: float = 120.0,
            step: float = 0.05) -> HTable:
    """H(u) = E_X[(e^{-lam u} - e^{-lam X}) 1{X > u}] on a grid. Left of u_min the
    exact form e^{-lam u} - E[e^{-lam X}] is linear-exponential; the grid starts low
    enough that drone times never reach it (u >= -tau' >= -40 min)."""
    u = np.arange(u_min, u_max + step, step)
    ex = np.exp(-lam * x_nodes)
    h = np.empty_like(u)
    for a in range(0, len(u), 500):
        uu = u[a:a + 500, None]
        h[a:a + 500] = ((np.exp(-lam * uu) - ex[None, :]) * (x_nodes[None, :] > uu)).mean(1)
    return HTable(u, h)


# --- drone ---------------------------------------------------------------------

def bearing_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Initial bearing a->b (degrees from north), local flat approximation."""
    pa, pb = local_km(a), local_km(b)
    dx, dy = pb[:, 0] - pa[:, 0], pb[:, 1] - pa[:, 1]
    return (np.degrees(np.arctan2(dx, dy)) + 360) % 360


def along_track_ms(wind_ms: np.ndarray, wind_from_deg: np.ndarray, track_deg: np.ndarray) -> np.ndarray:
    """Tailwind component (+ helps). Wind blowing FROM theta pushes toward theta+180,
    so the component along track beta is -w cos(theta - beta);
    the crosswind enters through the wind triangle in pairs._pair_gain."""
    return -wind_ms * np.cos(np.radians(wind_from_deg - track_deg))


def cross_track_ms(wind_ms: np.ndarray, wind_from_deg: np.ndarray, track_deg: np.ndarray) -> np.ndarray:
    """Magnitude of the wind component perpendicular to the track."""
    return np.abs(wind_ms * np.sin(np.radians(wind_from_deg - track_deg)))
