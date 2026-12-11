"""
Fit the log-distance path-loss model   RSSI(d) = P0 - 10 n log10(d / 1 m)
Usage:  python analyze_pathloss.py [wifi_log_....csv ...]     (default: newest log)
Set ROUTER_POS in config.py first (same coordinates as the markers).
"""
import glob, os, sys
import numpy as np
import matplotlib.pyplot as plt
import config as C

def fit_pathloss(d, rssi):
    x = np.log10(d)
    A = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(A, rssi, rcond=None)
    res = rssi - A @ coef
    dof = len(x) - 2
    s2 = res @ res / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    P0, slope = coef
    r2 = 1 - (res @ res) / np.sum((rssi - rssi.mean()) ** 2)
    return dict(P0=P0, n=-slope / 10, se_n=np.sqrt(cov[1, 1]) / 10, se_P0=np.sqrt(cov[0, 0]),
                sigma=np.sqrt(s2), r2=r2, N=len(x))

def main():
    if C.ROUTER_POS is None:
        sys.exit("Set ROUTER_POS = (x, y, z) in config.py (measure the router position in marker coordinates).")
    files = sys.argv[1:] or sorted(glob.glob("wifi_log_*.csv"))[-1:]
    if not files:
        sys.exit("No wifi_log_*.csv found.")
    data = np.vstack([np.genfromtxt(f, delimiter=",", skip_header=1) for f in files])
    xyz, rssi = data[:, 1:4], data[:, 4]
    d = np.linalg.norm(xyz - np.array(C.ROUTER_POS), axis=1)
    keep = d >= 0.3                                    # near field: model not valid
    d, rssi, xyz = d[keep], rssi[keep], xyz[keep]
    if len(d) < 10:
        sys.exit("Fewer than 10 usable samples - walk around more.")
    r = fit_pathloss(d, rssi)
    span = d.max() / d.min()
    print(f"samples: {r['N']}   distance range: {d.min():.2f} - {d.max():.2f} m")
    print(f"path-loss exponent n = {r['n']:.2f} +/- {r['se_n']:.2f}   (free space: 2)")
    print(f"P0 (RSSI at 1 m)     = {r['P0']:.1f} +/- {r['se_P0']:.1f} dBm")
    print(f"scatter sigma        = {r['sigma']:.1f} dB    R^2 = {r['r2']:.2f}")
    if span < 3:
        print("WARNING: distance range is small (max/min < 3); n is poorly determined.")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(d, rssi, s=8, alpha=.4, label="measurements")
    dd = np.linspace(d.min(), d.max(), 200)
    ax[0].plot(dd, r["P0"] - 10 * r["n"] * np.log10(dd), "r", lw=2, label=f"fit  n = {r['n']:.2f}")
    ax[0].plot(dd, r["P0"] - 20 * np.log10(dd), "k--", label="free space (n = 2), same P0")
    ax[0].set_xscale("log"); ax[0].set_xlabel("distance to router (m)"); ax[0].set_ylabel("RSSI (dBm)")
    ax[0].legend(); ax[0].grid(alpha=.3, which="both")
    sc = ax[1].scatter(xyz[:, 0], xyz[:, 1], c=rssi, cmap="RdYlGn", s=25)
    ax[1].plot(C.ROUTER_POS[0], C.ROUTER_POS[1], "b^", ms=14, label="router")
    ax[1].set_aspect("equal"); ax[1].set_xlabel("x (m)"); ax[1].set_ylabel("y (m)"); ax[1].legend()
    fig.colorbar(sc, ax=ax[1], label="RSSI (dBm)")
    fig.tight_layout(); fig.savefig("pathloss_fit.png", dpi=150)
    print("saved pathloss_fit.png"); plt.show()

if __name__ == "__main__":
    main()
