# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Two 2021 extremes at a 5-day lead: the June Pacific Northwest heatwave (T2M
with Z500 contours) and the November Ross Sea bomb low (MSLP with 10 m wind
arrows on a south-polar view with a zoom inset).

uv run -m docs.project.scratch.events arb3
"""

import argparse
from pathlib import Path
from typing import NamedTuple, cast

import matplotlib

matplotlib.use("Agg")
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.path as mpath
import matplotlib.pyplot as plt
import numpy as np
import torch
from cartopy.mpl.geoaxes import GeoAxes
from cartopy.util import add_cyclic_point
from matplotlib.contour import QuadContourSet

from dataset import ERA5Rollout
from train import load

COLS = ("Initial", "Pred ens. 1", "ERA5")
TEMP_CH = ("2m_temperature", "geopotential_500")
WIND_CH = (
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
)
DATA = ccrs.PlateCarree()


class Case(NamedTuple):
    index: int
    extent: tuple[float, float, float, float]
    proj: ccrs.Projection
    shade: np.ndarray
    contour: np.ndarray
    locators: tuple
    wind: bool = False
    show_wind: bool = True
    shade_speed: bool = False  # shade 10 m wind speed, contour MSLP
    arrow_color: str = "0.1"
    circular: bool = False
    zones: tuple[tuple[float, float], ...] = ()  # longitude bands labels may sit in
    days: int | None = None
    inset: tuple[float, float, float, float] | None = None
    cmap: str = "Spectral_r"
    label: str = "T2M [°C]"


HEAT = Case(
    700,  # 2021-06-25 00z -> 06-30 00z
    (-155, -95, 28, 66),
    ccrs.LambertConformal(
        central_longitude=-125, central_latitude=47, standard_parallels=(35, 58)
    ),
    np.arange(0, 45.1, 2.5),
    np.arange(5400, 6001, 60),
    (range(-150, -90, 15), range(30, 70, 10)),
    days=5,
    zones=((-154, -132), (-114, -98)),
)
ANTARCTIC = Case(
    1248,  # 2021-11-09 00z -> 11-14 00z, Ross Sea bomb low
    (-180, 180, -90, -45),
    ccrs.SouthPolarStereo(),
    np.arange(920, 1053, 4),
    np.arange(920, 1053, 8),
    (range(-180, 180, 60), range(-80, -40, 20)),
    wind=True,
    show_wind=False,
    circular=True,
    cmap="RdBu_r",
    label="MSLP [hPa]",
)
ANTARCTIC_WIND = ANTARCTIC._replace(
    shade=np.arange(0, 24.1, 2),
    shade_speed=True,
    cmap="YlGnBu",
    label="10 m wind [m s⁻¹]",
    arrow_color="white",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("experiment")
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--members", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--polar", choices=("mslp", "wind"), default="mslp")
    p.add_argument("--output", default=None)
    return p.parse_args()


@torch.inference_mode()
def rollout(netp, case: Case, days: int, members: int):
    steps = days * 4
    ds = ERA5Rollout(steps=(steps,))
    x, ys, f = (t.cuda() for t in ds[case.index])
    y = x.expand(members, -1, -1, -1)
    for s in range(steps):
        y = netp(y, f[s].expand(members, -1, -1, -1))
    c = [ds.names.index(n) for n in (WIND_CH if case.wind else TEMP_CH)]
    fields = [v.float().cpu().numpy() for v in (x[c], y[0, c], ys[0, c])]
    lat, lon = ds.lat_lon
    lon = np.where(lon > 180, lon - 360, lon)
    order = np.argsort(lon)
    times = (ds._times[case.index], ds._times[case.index + steps])
    return [v[:, :, order] for v in fields], (lat, lon[order]), times


def titles(times, days: int) -> list[str]:
    stamp = f"{str(times[0])[:10]} {str(times[0])[11:13]}z"
    lead = f"+{days} day"
    return [f"{COLS[0]} ({stamp})"] + [f"{c} ({lead})" for c in COLS[1:]]


def boundary(extent: tuple[float, ...]) -> mpath.Path:
    lo0, lo1, la0, la1 = extent
    lons, lats = np.linspace(lo0, lo1, 60), np.linspace(la0, la1, 60)
    edge = np.r_[
        np.c_[lons, np.full(60, la0)],
        np.c_[np.full(60, lo1), lats],
        np.c_[lons[::-1], np.full(60, la1)],
        np.c_[np.full(60, lo0), lats[::-1]],
    ]
    return mpath.Path(np.r_[edge, edge[:1]])


def circle() -> mpath.Path:
    t = np.linspace(0, 2 * np.pi, 200)
    return mpath.Path(np.c_[np.sin(t), np.cos(t)] * 0.5 + 0.5)


def aspect(proj, extent: tuple[float, ...]) -> float:
    lo0, lo1, la0, la1 = extent
    lons, lats = np.linspace(lo0, lo1, 60), np.linspace(la0, la1, 60)
    pts = np.r_[
        np.c_[lons, np.full(60, la0)],
        np.c_[lons, np.full(60, la1)],
        np.c_[np.full(60, lo0), lats],
        np.c_[np.full(60, lo1), lats],
    ]
    xy = proj.transform_points(DATA, pts[:, 0], pts[:, 1])[:, :2]
    dx, dy = np.ptp(xy, axis=0)
    return float(dy / dx)


def arrows(proj, extent, lat, lon, u, w, n: int):
    """Sample winds on a grid that is evenly spaced on the map, not in lon/lat."""
    lo0, lo1, la0, la1 = extent
    lons, lats = np.linspace(lo0, lo1, 80), np.linspace(la0, la1, 80)
    edge = np.r_[
        np.c_[lons, np.full(80, la0)],
        np.c_[lons, np.full(80, la1)],
        np.c_[np.full(80, lo0), lats],
        np.c_[np.full(80, lo1), lats],
    ]
    xy = proj.transform_points(DATA, edge[:, 0], edge[:, 1])[:, :2]
    (x0, y0), (x1, y1) = np.nanmin(xy, 0), np.nanmax(xy, 0)
    gx, gy = np.meshgrid(np.linspace(x0, x1, n), np.linspace(y0, y1, n))
    ll = DATA.transform_points(proj, gx.ravel(), gy.ravel())[:, :2]
    plon, plat = ll[:, 0], ll[:, 1]
    keep = np.isfinite(plon) & (plat >= la0) & (plat <= la1)
    if lo1 - lo0 < 360:
        keep &= (plon >= lo0) & (plon <= lo1)
    plon, plat = plon[keep], plat[keep]
    i = np.abs(lat[:, None] - plat[None]).argmin(0)
    j = np.abs(((lon[:, None] - plon[None] + 180) % 360) - 180).argmin(0)
    return plon, plat, u[i, j], w[i, j]


def label_inside(
    ax, cs, proj, extent, zones=(), margin=(7, 5), size=9, sep=0.17
) -> None:
    """Label contours inside the map, spaced out and inside the given bands."""
    lo0, lo1, la0, la1 = extent
    mx, my = margin
    kx = float(np.cos(np.deg2rad((la0 + la1) / 2)))  # degrees -> comparable distance
    gap = sep * float(np.hypot((lo1 - lo0) * kx, la1 - la0))
    spots: list[np.ndarray] = []

    def spread(points: np.ndarray) -> np.ndarray:
        if not len(spots):
            return np.full(len(points), np.inf)
        d = np.array(spots)[None] - points[:, None]
        return np.hypot(d[..., 0] * kx, d[..., 1]).min(1)

    for level, path in zip(cs.levels, cs.get_paths()):
        cand = []
        for seg in path.to_polygons(closed_only=False):
            if len(seg) < 3:
                continue
            inside = (
                (seg[:, 0] > lo0 + mx)
                & (seg[:, 0] < lo1 - mx)
                & (seg[:, 1] > la0 + my)
                & (seg[:, 1] < la1 - my)
            )
            if zones:
                inside &= np.any(
                    [(seg[:, 0] > a) & (seg[:, 0] < b) for a, b in zones], axis=0
                )
            cand.append(seg[inside])
        cand = np.concatenate(cand) if cand else np.empty((0, 2))
        for _ in range(2):  # up to two labels per contour
            if not len(cand):
                break
            far = spread(cand)
            k = int(far.argmax())
            if far[k] < gap:
                break
            spots.append(cand[k])
            ax.clabel(
                cs,
                [level],
                fmt="%d",
                fontsize=size,
                inline=True,
                inline_spacing=2,
                manual=[proj.transform_point(cand[k, 0], cand[k, 1], DATA)],
            )
            cand = cand[spread(cand) >= gap]


def paint(ax, grid, fill, line, arrow, case, labels: bool, scale=185, width=0.0055):
    lonf, latf = grid
    cf = ax.contourf(
        lonf,
        latf,
        fill,
        case.shade,
        cmap=case.cmap,
        extend="max" if case.shade_speed else "both",
        transform=DATA,
    )
    if len(case.contour):
        cs = ax.contour(
            lonf, latf, line, case.contour, colors="k", linewidths=0.7, transform=DATA
        )
        if labels:
            for txt in ax.clabel(cs, cs.levels[::3], fmt="%d", fontsize=9):
                txt.set_zorder(2)
    q = (
        None
        if arrow is None
        else ax.quiver(
            *arrow,
            transform=DATA,
            scale=scale,
            width=width,
            headwidth=3.4,
            headlength=4.0,
            headaxislength=3.4,
            color=case.arrow_color,
            zorder=2,
        )
    )
    ax.add_feature(cfeature.LAND, facecolor="0.88", edgecolor="none", zorder=2.5)
    ax.coastlines(linewidth=0.9, zorder=3)
    return cf, q


def row(axes, fields, lat_lon, times, days: int, case: Case):
    lat, lon = lat_lon
    lat_p = np.r_[-90, lat] if case.circular else lat
    cf: QuadContourSet | None = None
    q = None
    for k, (ax, v) in enumerate(zip(axes, fields)):
        ax.set_extent(case.extent, DATA)
        if case.circular:
            ax.set_boundary(circle(), transform=ax.transAxes)
        else:
            ax.set_boundary(boundary(case.extent), transform=DATA)
        if case.wind:
            p, u, w = v[0] / 100, v[1], v[2]
            speed = np.hypot(u, w)
            if case.circular:
                p = np.r_[np.full((1, len(lon)), p[0].mean()), p]
                speed = np.r_[np.full((1, len(lon)), speed[0].mean()), speed]
                speed = add_cyclic_point(speed, coord=lon)[0]
                p, lonf = add_cyclic_point(p, coord=lon)
            else:
                lonf = lon
            fill = speed if case.shade_speed else p
            grid = (lonf, lat_p)
            cf, q = paint(
                ax,
                grid,
                fill,
                p,
                arrows(case.proj, case.extent, lat, lon, u, w, 17)
                if case.show_wind
                else None,
                case,
                not case.shade_speed,
            )
            if case.inset:
                lo0, lo1, la0, la1 = case.inset
                ax.plot(
                    [lo0, lo1, lo1, lo0, lo0],
                    [la0, la0, la1, la1, la0],
                    color="k",
                    lw=2.0,
                    transform=DATA,
                    zorder=5,
                )
                iproj = ccrs.Stereographic(
                    central_latitude=(la0 + la1) / 2,
                    central_longitude=(lo0 + lo1) / 2,
                    true_scale_latitude=(la0 + la1) / 2,
                )
                bw = 0.42
                bh = bw * aspect(iproj, case.inset)
                axin = cast(
                    GeoAxes,
                    ax.inset_axes((1 - bw, 1 - bh, bw, bh), projection=iproj),
                )
                axin.set_extent(case.inset, DATA)
                paint(
                    axin,
                    grid,
                    fill,
                    p,
                    arrows(iproj, case.inset, lat, lon, u, w, 10)
                    if case.show_wind
                    else None,
                    case,
                    False,
                    scale=140,
                    width=0.009,
                )
                for sp in axin.spines.values():
                    sp.set(color="k", linewidth=2.0)
        else:
            t2m, z = v[0] - 273.15, v[1] / 9.80665
            cf = ax.contourf(
                lon, lat, t2m, case.shade, cmap=case.cmap, extend="both", transform=DATA
            )
            if case.shade[0] < 0:
                ax.contour(
                    lon, lat, t2m, [0], colors="w", linewidths=1.8, transform=DATA
                )
            cs = ax.contour(
                lon, lat, z, case.contour, colors="k", linewidths=1.0, transform=DATA
            )
            label_inside(ax, cs, case.proj, case.extent, case.zones)
            ax.add_feature(cfeature.BORDERS, linewidth=0.7)
            ax.add_feature(cfeature.STATES, linewidth=0.4, edgecolor="0.45")
        ax.coastlines(linewidth=0.9, zorder=3)
        gl = ax.gridlines(
            draw_labels="x" if case.circular else True,
            linestyle="--",
            color="0.45",
            alpha=0.7,
            linewidth=0.6,
            zorder=3.5,
        )
        gl.xlocator, gl.ylocator = (plt.FixedLocator(t) for t in case.locators)
        gl.xlabel_style = gl.ylabel_style = {"size": 10, "color": "0.3"}
        gl.rotate_labels = False
        gl.x_inline = gl.y_inline = False
        gl.top_labels = gl.right_labels = False
        ax.set_title(titles(times, days)[k], size=16)
    assert cf is not None
    return cf, q


def main(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    netp = load(Path("experiments", args.experiment, "final.pt"))
    cases = (HEAT, ANTARCTIC if args.polar == "mslp" else ANTARCTIC_WIND)
    leads = [c.days or args.days for c in cases]
    runs = [rollout(netp, c, d, args.members) for c, d in zip(cases, leads)]

    ratios = [1.0 if c.circular else aspect(c.proj, c.extent) for c in cases]
    left, right, wspace, hspace = 0.045, 0.9, 0.18, 0.16
    width = 11.8
    panel = width * (right - left) / (len(COLS) + (len(COLS) - 1) * wspace)
    height = panel * sum(ratios) * (1 + hspace) / 0.9

    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(
        len(cases),
        len(COLS),
        height_ratios=ratios,
        left=left,
        right=right,
        bottom=0.03,
        top=0.95,
        wspace=wspace,
        hspace=hspace,
    )
    for r, case in enumerate(cases):
        axes = [
            cast(GeoAxes, fig.add_subplot(gs[r, k], projection=case.proj))
            for k in range(len(COLS))
        ]
        cf, q = row(axes, *runs[r], leads[r], case)
        box = axes[-1].get_position()
        cax = fig.add_axes((0.915, box.y0, 0.014, box.y1 - box.y0))
        bar = fig.colorbar(cf, cax=cax, ticks=case.shade[::4])
        bar.set_label(case.label, size=15)
        cax.tick_params(labelsize=12)
        if q is not None:
            axes[-1].quiverkey(
                q,
                0.76,
                -0.05,
                10,
                "10 m s⁻¹",
                labelpos="E",
                fontproperties={"size": 12},
            )
    fig.canvas.draw()  # drop any contour label that spills past the map boundary
    for ax in fig.axes:
        edge = ax.patch.get_path().transformed(ax.patch.get_transform())
        for txt in list(ax.texts):
            tb = txt.get_window_extent()
            corners = ((tb.x0, tb.y0), (tb.x1, tb.y0), (tb.x0, tb.y1), (tb.x1, tb.y1))
            if not all(edge.contains_point(c) for c in corners):
                txt.remove()
    out = args.output or "docs/project/assets/figures/events.png"
    fig.savefig(out, dpi=300)
    print(f"saved -> {out}", flush=True)


if __name__ == "__main__":
    main(parse_args())
