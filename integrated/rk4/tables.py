"""CADRE table fits and case-specific geometry data."""

from pathlib import Path

import numpy as np

from . import environment as env
from . import mbi
from cadre_common.constants import num_ctrl, panel_side


def read_tables(data_dir):
    """The exposed area, cell voltage, and antenna gain fits of the CADRE data files."""
    data_dir = Path(data_dir)

    # Solar_ExposedArea of solar.py
    raw1 = np.genfromtxt(data_dir / "Area10.txt")
    raw2 = np.loadtxt(data_dir / "Area_all.txt")
    na, nz, ne = 10, 73, 37

    angle = raw1[:na].copy()
    azimuth = raw1[na : na + nz].copy()
    elevation = raw1[na + nz - 1 : na + nz - 1 + ne].copy()
    azimuth[nz - 1] = 2.0 * np.pi
    angle[0], angle[-1] = 0.0, np.pi / 2.0
    azimuth[0], azimuth[-1] = 0.0, 2 * np.pi
    elevation[0], elevation[-1] = 0.0, np.pi

    cells = np.zeros((na, nz, ne, 84))
    flat_size = na * nz * ne
    for p in range(12):
        for c in range(7):
            cells[:, :, :, 7 * p + c] = raw2[7 * p + c][119 : 119 + flat_size].reshape(
                (na, nz, ne)
            )
    solar = mbi.MBI(cells, [angle, azimuth, elevation], [4, 10, 8], [4, 4, 4])

    # Power_CellVoltage of power.py
    dat = np.genfromtxt(data_dir / "curve.dat")
    nT, nA, nI = (int(v) for v in dat[:3])
    T = dat[3 : 3 + nT]
    A = dat[3 + nT : 3 + nT + nA]
    I = dat[3 + nT + nA : 3 + nT + nA + nI]
    V = dat[3 + nT + nA + nI :].reshape((nT, nA, nI), order="F")
    voltage = mbi.MBI(V, [T, A, I], [6, 6, 15], [3, 3, 3])

    # Comm_GainPattern of comm.py
    rawGdata = np.genfromtxt(data_dir / "Gain.txt")
    rawG = (10 ** (rawGdata / 10.0)).reshape((361, 361), order="F")
    az = np.linspace(0, 2 * np.pi, 361)
    el = np.linspace(0, 2 * np.pi, 361)
    gain = mbi.MBI(rawG, [az, el], [15, 15], [4, 4])

    return {
        "solar": solar.coefficients(),
        "solar_cx": [np.asarray(cx, dtype=float) for cx in solar.Cx],
        "voltage": voltage.coefficients()[..., 0],
        "voltage_cx": [np.asarray(cx, dtype=float) for cx in voltage.Cx],
        "gain": gain.coefficients()[..., 0],
        "gain_cx": [np.asarray(cx, dtype=float) for cx in gain.Cx],
    }


def load_tables(data_dir, cache):
    """Read the table fits saved by an earlier run or fit them from the CADRE data files."""
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            out = {name: f[name] for name in ("solar", "voltage", "gain")}
            for name in ("solar", "voltage", "gain"):
                out[f"{name}_cx"] = [
                    f[f"{name}_cx{i}"] for i in range(3 if name != "gain" else 2)
                ]
        return out

    print("Fitting the CADRE tables with the MBI port")
    tables = read_tables(data_dir)

    flat = {name: tables[name] for name in ("solar", "voltage", "gain")}
    for name in ("solar", "voltage", "gain"):
        for i, cx in enumerate(tables[f"{name}_cx"]):
            flat[f"{name}_cx{i}"] = cx
    np.savez(cache, **flat)

    return load_tables(data_dir, cache)


def control_weights(t_param):
    """Weights and first indices of the four nonzero control basis functions at spline parameters."""
    knots = mbi.knotopen(4, num_ctrl)
    weights = np.zeros((len(t_param), 4))
    first = np.zeros(len(t_param), dtype=int)
    for i, t in enumerate(t_param):
        weights[i], first[i] = mbi.basis(4, t, knots)
    return weights, first


def area_tables(tables, elevation):
    """Exposed area table of every panel at every node with its elevation axis contracted."""
    C = tables["solar"]
    t_el = mbi.inverse(tables["solar_cx"][2], 4, elevation)
    B = mbi.basis_values(4, 8, t_el)

    # Axes of the fin angle, azimuth, elevation, and cell with the cells of panel p at 7 p to 7 p + 6
    D = np.einsum("abcq,nc->nbaq", C, B).reshape(len(elevation), 10, 4, 12, 7)
    return D.transpose(0, 3, 1, 2, 4).reshape(12 * len(elevation), 10, 28)


def case_data(tables, r_e2b_I, LD, t):
    """Data of the Panel and Comm components of one case at the time points t."""
    geo = env.geometry(r_e2b_I, LD, t)
    n = len(t)
    panels = 12 * n

    # Voltage axes of temperature, area, and current with the current along the rows
    V = tables["voltage"]

    return geo, {
        "panel.area": area_tables(tables, geo["elevation"]),
        "panel.sun": np.repeat(geo["sun"].T, 12, axis=0),
        "panel.LOS": np.repeat(geo["LOS"], 12),
        "panel.mcp": np.tile([panel_side(p)[1] for p in range(12)], n),
        "panel.cx_fin": np.tile(tables["solar_cx"][0], (panels, 1)),
        "panel.cx_az": np.tile(tables["solar_cx"][1], (panels, 1)),
        "panel.cx_T": np.tile(tables["voltage_cx"][0], (panels, 1)),
        "panel.cx_A": np.tile(tables["voltage_cx"][1], (panels, 1)),
        "panel.cx_I": np.tile(tables["voltage_cx"][2], (panels, 1)),
        "panel.voltage": np.tile(V.transpose(2, 0, 1).reshape(15, 36), (panels, 1, 1)),
        "comm.ground": geo["ground"].T,
        "comm.dist": geo["dist"],
        "comm.CommLOS": geo["CommLOS"],
        "comm.cx_az": np.tile(tables["gain_cx"][0], (n, 1)),
        "comm.cx_el": np.tile(tables["gain_cx"][1], (n, 1)),
        "comm.gain": np.tile(tables["gain"], (n, 1, 1)),
    }
