"""Canadian coastal fast-ice stations (CanCoast) vs model ice thickness.

Run with: /home/axel/miniforge3/envs/pangeo312_m2/bin/python -I cancoast_check.py <outdir> name=spec [name=spec ...]
  spec  nc:<dir>                        CAPMAS-style netCDF (hiday/aiday/snow .H<y>.nc), grid from the files
        raw:<grid>:<dir>[,<dir>...]     Zhang raw binary (hiday/aiday daily, snow monthly SWE), e.g. raw:360X120_NG:/data/...
  e.g.  1c=nc:/data/axel0/model_results/912X672/1c/nc/  G2_cfs=raw:360X120_NG:/data/leads1/axel/output/30_360_120/G2_cfs
Options: --maxdist 50 (km, nearest ocean cell with model data), --y0 1979, --reuse (use existing matched_<run>.csv)

Why a separate check (2026-12-10, see ~/claude-notes/cancoast-fastice-thickness.md): these stations are drill holes in
first-year fast ice next to the coast. The general CDR check (model_validation checks/thickness_cdr.py) leaves them out.
What this check does differently, following the PIOMAS-20C paper (Schweiger et al. 2019) and fixing its loose ends:
- Observations are ice-only point thickness, so the model is compared as ice-only too: h_ice = mean over the month's
  days of hiday/aiday (days with aiday > 0.15). The effective thickness (heff, what thickCDR compared up to 2026-11-05)
  and obs*a vs heff (what the paper text says) are given for reference. The paper code did heff*a (= h a^2): not used.
- Nearest ocean cell that has model data, within --maxdist; the distance is reported per station. Coastal cells of
  coarse grids lie well offshore, so read the station table with the distance in mind.
- Isachsen: IC1 ("old ice" record, multiyear) is left out; YIC is first-year ice. Both end before 1979, so they do not
  enter model runs from 1979. LT1 and YLT are two Alert sites with the same first-year cycle: both kept.
- Observations: CDR CanCoast monthly means (1947-2013) before Oct 2002; ECCC Ice Thickness Program file 2002 to
  July 2024 (weekly, sea-ice stations only, visual estimates dropped) averaged per month from Oct 2002 on.
  The CDR and ECCC monthly means in the 2002-2013 overlap are compared in cdr_vs_eccc_overlap.csv.
Outputs in <outdir>: matched_<run>.csv, stations.csv (per station and run), annual_max.csv, summary.csv,
growth_curves.png, annual_max_timeseries.png, annual_max_anomalies.png.
"""
import os, sys, glob
import numpy as np, pandas as pd, xarray as xr
sys.path.insert(0, os.path.expanduser("~/ax_python_lib/im")); import ax_im_utils as im
from sklearn.neighbors import BallTree

CDR = "/home/axel/projects/sea_ice_cdr/idl/axel_cdr/ncdf_dir/uThickCDR_summaries.20251010_V1.0.nc"
ECCC = "/data/axel0/thickCDR/CanCoast/ITP_2002_download/Ice_thickness_2002_to_July_2024-{}.csv"
ECCC_SEA = ["Alert LT1", "Alert YLT", "Cambridge Bay", "Coral Harbour", "Eureka", "Hall Beach", "Iqaluit", "Resolute"]
MBS = "/data/axel0/thickCDR/Utqiagvik_MBS_doi10.18739_A2D08X/BRW_MBS_{}.csv"   # UAF Utqiagvik mass-balance site
MBS_LATLON = (71.369, -156.535)   # mean of the yearly sites (all within ~2 km)
MBS_SKIP = {2009: range(1, 13), 2015: [6]}   # metadata: 2009 thickness too thin; 2015 melt-season thickness unreliable
EXCLUDE = ["IC1"]          # Isachsen old (multiyear) ice
AMIN = 0.15                # days with less ice do not give an ice-only thickness


def read_obs():
    d = xr.open_dataset(CDR)
    c = d.isel(cdr_index=(d.SOURCE == "CanCoast").values)
    o = pd.DataFrame(dict(st=c.PLATFORM.values.astype(str), year=c.YEAR.values.astype(int), month=c.MONTH.values.astype(int),
                          lat=c.LAT.values, lon=c.LON.values, obs=c.THICK[:, 0].values,
                          snow_obs=c.SNOW_DEPTH.values.reshape(c.sizes["cdr_index"], -1)[:, 0]))
    o = o[~o.st.isin(EXCLUDE) & np.isfinite(o.obs)]
    o["src"] = "CDR"
    loc = o.groupby("st")[["lat", "lon"]].mean()
    e = []
    for name in ECCC_SEA:
        f = ECCC.format(name)
        x = pd.read_csv(f)
        x.columns = ["st", "name", "date", "h", "s", "surf", "water", "method"]
        x["date"] = pd.to_datetime(x.date, errors="coerce")
        x = x[(x.method != 0) & x.date.notna() & (x.date <= "2024-12-31") & np.isfinite(x.h)]
        x["year"], x["month"] = x.date.dt.year, x.date.dt.month
        e.append(x)
    e = pd.concat(e)
    em = e.groupby(["st", "year", "month"]).agg(obs=("h", "mean"), snow_obs=("s", "mean"), nobs=("h", "size")).reset_index()
    em[["obs", "snow_obs"]] /= 100.
    em = em.join(loc, on="st")
    if em.lat.isna().any():
        raise ValueError(f"ECCC stations without CDR location: {em[em.lat.isna()].st.unique()}")
    # overlap check, then CDR before Oct 2002 + ECCC from Oct 2002
    ov = o.merge(em, on=["st", "year", "month"], suffixes=("_cdr", "_eccc"))
    t = lambda df: df.year * 12 + df.month
    em["src"] = "ECCC"
    obs = pd.concat([o[t(o) < 2002 * 12 + 10], em[t(em) >= 2002 * 12 + 10], read_mbs()], ignore_index=True)
    return obs, ov


def read_mbs():
    """Utqiagvik (Barrow) fast-ice mass-balance site 2006-2016, station 'BRW': daily medians of Hi and snow
    (mean of the valid Hs sensors), monthly means of days, months with >= 10 valid days"""
    out = []
    for f in sorted(glob.glob(MBS.format("*"))):
        import io
        x = pd.read_csv(io.StringIO(open(f, newline="").read().replace("\r\n", "\n").replace("\r", "\n")))
        x.columns = [c.strip() for c in x.columns]
        x = x[[c for c in x.columns if c in ("Year", "DOY", "Hi") or c.replace(" ", "").startswith("Hs(")]]
        x = x.apply(pd.to_numeric, errors="coerce").replace(-9999, np.nan).dropna(subset=["Year", "DOY"])
        x = x[(x.Year > 2000) & (x.Year < 2030) & (x.DOY >= 1) & (x.DOY <= 366)]
        hs = x[[c for c in x.columns if c.replace(" ", "").startswith("Hs(")]].where(lambda v: (v >= 0) & (v < 2))
        d = pd.DataFrame(dict(date=pd.to_datetime(x.Year.astype(int).astype(str), format="%Y") + pd.to_timedelta(x.DOY.astype(int) - 1, unit="D"),
                              hi=x.Hi.where((x.Hi > 0) & (x.Hi < 4)), hs=hs.mean(axis=1)))
        d = d.groupby("date").median()
        d["year"], d["month"] = d.index.year, d.index.month
        mm = d.groupby(["year", "month"]).agg(obs=("hi", "mean"), snow_obs=("hs", "mean"), nobs=("hi", "count")).reset_index()
        out.append(mm[mm.nobs >= 10])
    m = pd.concat(out)
    m = m[[mo not in MBS_SKIP.get(y, []) for y, mo in zip(m.year, m.month)]]
    return m.assign(st="BRW", lat=MBS_LATLON[0], lon=MBS_LATLON[1], src="UAF-MBS")


class NcRun:
    """CAPMAS-style netCDF: hiday(sit), aiday(sic) daily, snow(sisnthick, depth) monthly"""
    def __init__(self, d):
        self.d = d
        with xr.open_dataset(sorted(glob.glob(d + "hiday.H*.nc"))[0]) as ds:
            self.lat, self.lon = ds.lat.values, ds.lon.values
            self.has = np.isfinite(ds.sit.isel(time=0).values)
        self.vec = None   # no velocities: thickness only (fast-ice motion is the EM26 validation's job)
        self.years = sorted(int(f.split(".H")[-1][:4]) for f in glob.glob(d + "hiday.H*.nc"))

    def cells(self, iy, ix):
        pass

    def year(self, y, iy, ix):
        import netCDF4
        def rd(v, var, jy, jx):
            with netCDF4.Dataset(f"{self.d}{v}.H{y}.nc") as ds:
                return np.stack([np.ma.filled(ds[var][:, a, b].astype("f8"), np.nan) for a, b in zip(jy, jx)], 1)
        h, a, s = rd("hiday", "sit", iy, ix), rd("aiday", "sic", iy, ix), rd("snow", "sisnthick", iy, ix)
        return h, a, s, None


class RawRun:
    """Zhang raw output: hiday, aiday (365 daily records), snow (12 monthly, SWE -> depth x3); no daily velocity"""
    def __init__(self, grid, dirs):
        sc = im.getAncilData(grid)[0]
        self.lat, self.lon = sc.lat.values, sc.lon.values
        self.shape = self.lat.shape
        self.has = (sc.OceanMask.values > 0) & (np.arange(self.shape[0])[:, None] > 2)
        self.files = {}
        for d in dirs:
            for f in glob.glob(d + "/hiday.H????"):
                self.files[int(f[-4:])] = d
        self.years = sorted(self.files)
        self.vec = None

    def cells(self, iy, ix):
        pass

    def year(self, y, iy, ix):
        d, n = self.files[y], self.shape[0] * self.shape[1]
        k = np.ravel_multi_index((iy, ix), self.shape)
        rd = lambda v, nt: np.fromfile(f"{d}/{v}.H{y}", "<f4").reshape(nt, n)[:, k].astype("f8")
        return rd("hiday", 365), rd("aiday", 365), rd("snow", 12) * 3., None


def nanmean0(x):
    with np.errstate(invalid="ignore"):
        n = np.isfinite(x).sum(0)
        return np.where(n > 0, np.nansum(x, 0) / np.maximum(n, 1), np.nan)


def lon180(x):
    return ((x + 180) % 360) - 180


def model_monthly(run, stations, maxdist):
    """nearest cell with model data for each station, then monthly model values"""
    m = run.has.ravel()
    idx = np.flatnonzero(m)
    t = BallTree(np.deg2rad(np.c_[run.lat.ravel()[m], lon180(run.lon).ravel()[m]]), metric="haversine")
    dist, j = t.query(np.deg2rad(np.c_[stations.lat.values, lon180(stations.lon.values)]), k=1)
    st = stations.copy()
    st["dist_km"] = dist[:, 0] * 6371.
    st["cell_lat"] = run.lat.ravel()[idx[j[:, 0]]]
    st["cell_lon"] = lon180(run.lon.ravel()[idx[j[:, 0]]])
    st = st[st.dist_km <= maxdist]
    iy, ix = np.unravel_index(idx[j[:, 0]][stations.index.get_indexer(st.index)], run.lat.shape)
    run.cells(iy, ix)
    rows = []
    for y in run.years:
        h, a, s, spd = run.year(y, iy, ix)
        nd = h.shape[0]
        mon = pd.DatetimeIndex(pd.date_range(f"{y}-01-01", periods=nd, freq="D")).month.values  # 365-day year
        with np.errstate(invalid="ignore", divide="ignore"):
            hi = np.where(a > AMIN, h / a, np.nan)
        for mo in range(1, 13):
            sel = mon == mo
            am = a[sel].mean(0)
            r = dict(st=st.index.values, year=y, month=mo, heff=h[sel].mean(0), aice=am,
                     hice=nanmean0(hi[sel]),
                     ice_days=(a[sel] > AMIN).mean(0),
                     snow_mod=np.where(am > AMIN, s[mo - 1] / np.maximum(am, 1e-6), np.nan))
            rows.append(pd.DataFrame(r))
    return st, pd.concat(rows, ignore_index=True)


def stats(x, a, b):
    x = x[np.isfinite(x[a]) & np.isfinite(x[b])]
    if len(x) < 3:
        return dict(n=len(x))
    dd = x[b] - x[a]
    return dict(n=len(x), obs=x[a].mean(), mod=x[b].mean(), bias=dd.mean(), rmse=np.sqrt((dd ** 2).mean()), r=np.corrcoef(x[a], x[b])[0, 1])


def season(df):
    return np.where(df.month >= 8, df.year + 1, df.year)


def main():
    args = sys.argv[1:]
    out = args.pop(0)
    maxdist = float(args[args.index("--maxdist") + 1]) if "--maxdist" in args else 50.
    y0 = int(args[args.index("--y0") + 1]) if "--y0" in args else 1979
    specs = [a for a in args if "=" in a]
    os.makedirs(out, exist_ok=True)
    obs, ov = read_obs()
    ov.assign(diff=ov.obs_eccc - ov.obs_cdr).to_csv(f"{out}/cdr_vs_eccc_overlap.csv", index=False, float_format="%.3f")
    print(f"CDR vs ECCC monthly means 2002-2013: n {len(ov)}, mean diff {np.mean(ov.obs_eccc - ov.obs_cdr):+.3f} m, "
          f"max |diff| {np.abs(ov.obs_eccc - ov.obs_cdr).max():.2f} m")
    obs = obs[obs.year >= y0]
    stations = obs.groupby("st").agg(lat=("lat", "mean"), lon=("lon", "mean"), y_first=("year", "min"), y_last=("year", "max"))
    allm, sts, amax, summ = [], [], [], []
    for sp in specs:
        name, spec = sp.split("=", 1)
        if "--reuse" in args and os.path.exists(f"{out}/matched_{name}.csv"):   # skip the model reads
            m = pd.read_csv(f"{out}/matched_{name}.csv")
            print(f"{name}: reusing matched_{name}.csv")
        else:
            kind, rest = spec.split(":", 1)
            if kind == "nc":
                run = NcRun(rest if rest.endswith("/") else rest + "/")
            else:
                grid, dirs = rest.split(":", 1)
                run = RawRun(grid, dirs.split(","))
            print(f"{name}: {run.years[0]}-{run.years[-1]}, {len(run.years)} years")
            st, mm = model_monthly(run, stations, maxdist)
            m = obs.merge(mm, on=["st", "year", "month"]).join(st[["dist_km", "cell_lat", "cell_lon"]], on="st")
            m["obs_x_a"] = m.obs * m.aice
            m["run"] = name
            m.to_csv(f"{out}/matched_{name}.csv", index=False, float_format="%.3f")
        allm.append(m)
        for s, g in m.groupby("st"):
            sts.append(dict(run=name, st=s, dist_km=g.dist_km.iloc[0], lat=g.lat.iloc[0], lon=g.lon.iloc[0],
                            years=f"{g.year.min()}-{g.year.max()}",
                            **{f"{k}_{c}": v for c, (a, b) in dict(hice=("obs", "hice"), heff=("obs", "heff"), oxa=("obs_x_a", "heff"),
                                                                   snow=("snow_obs", "snow_mod")).items()
                               for k, v in stats(g, a, b).items()},
                            aice_mean=g.aice.mean()))
        # annual maximum: largest monthly mean Jan-Jul, seasons with >= 4 observed months Jan-Jul
        w = m[m.month <= 7].copy()
        w["season"] = season(w)
        for (s, yy), g in w.groupby(["st", "season"]):
            if g.obs.notna().sum() < 4 or g.hice.notna().sum() < 4:
                continue
            io, imd = g.obs.idxmax(), g.hice.idxmax()
            amax.append(dict(run=name, st=s, season=yy, obs_max=g.obs.max(), obs_month=g.month[io],
                             mod_max=g.hice.max(), mod_month=g.month[imd]))
        for per, sel in [("all", m.year > 0), ("1979-2001", m.year <= 2001), ("2002-2024", m.year >= 2002)]:
            g = m[sel]
            for c, (a, b) in dict(hice=("obs", "hice"), heff=("obs", "heff"), oxa=("obs_x_a", "heff"), snow=("snow_obs", "snow_mod")).items():
                summ.append(dict(run=name, period=per, compare=c, stations=g.st.nunique(), **stats(g, a, b)))
    sts = pd.DataFrame(sts); sts.to_csv(f"{out}/stations.csv", index=False, float_format="%.3f")
    amax = pd.DataFrame(amax); amax.to_csv(f"{out}/annual_max.csv", index=False, float_format="%.3f")
    summ = pd.DataFrame(summ); summ.to_csv(f"{out}/summary.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 250)
    print(summ.round(2).to_string(index=False))
    print(sts[["run", "st", "dist_km", "years", "n_hice", "obs_hice", "mod_hice", "bias_hice", "r_hice", "bias_heff", "obs_snow", "mod_snow", "aice_mean"]].round(2).to_string(index=False))
    if len(amax):
        a = amax.assign(d=amax.mod_max - amax.obs_max, dm=amax.mod_month - amax.obs_month)
        print("annual max (model - obs):")
        print(a.groupby("run").agg(n=("d", "size"), obs=("obs_max", "mean"), mod=("mod_max", "mean"), bias=("d", "mean"),
                                    r=("d", lambda x: np.corrcoef(a.loc[x.index, "obs_max"], a.loc[x.index, "mod_max"])[0, 1]),
                                    month_shift=("dm", "mean")).round(2).to_string())
        # year-to-year: anomalies from each station's mean, stations with >= 5 seasons
        a["oa"] = a.obs_max - a.groupby(["run", "st"]).obs_max.transform("mean")
        a["ma"] = a.mod_max - a.groupby(["run", "st"]).mod_max.transform("mean")
        a = a[a.groupby(["run", "st"]).oa.transform("size") >= 5]
        print("annual max anomalies (station mean removed, stations with >= 5 seasons): pooled r, and r per station")
        for r_, g in a.groupby("run"):
            per = {s_: round(float(np.corrcoef(x.oa, x.ma)[0, 1]), 2) for s_, x in g.groupby("st")}
            print(f"  {r_}: n {len(g)}, pooled r {np.corrcoef(g.oa, g.ma)[0, 1]:.2f}; {per}")
    figures(pd.concat(allm), amax, out)


def figures(m, amax, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    runs = list(dict.fromkeys(m.run))
    sts = sorted([s for s in m.st.unique() if (m.st == s).sum() >= 10], key=lambda s: m[m.st == s].lon.mean())
    n = len(sts); nc = 5; nr = int(np.ceil(n / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.5 * nr), sharex=True, sharey=True)
    order = [8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7]
    pos = {mo: i for i, mo in enumerate(order)}
    cols = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, s in zip(axs.flat, sts):
        g = m[m.st == s]
        # common months: obs climatology from the first run's matches (identical obs in all runs)
        clim = lambda df, v: df.groupby("month")[v].mean().reindex(order).set_axis(range(12))  # NaN gaps, season order
        o = clim(g[g.run == runs[0]], "obs")
        ax.plot(o.index, o.values, "k-o", ms=3, label="obs (ice-only)")
        for i, r in enumerate(runs):
            q = g[g.run == r]
            if len(q) == 0:
                continue
            ax.plot(range(12), clim(q, "hice").values, "-", color=cols[i], label=f"{r} h/a")
            ax.plot(range(12), clim(q, "heff").values, ":", color=cols[i], label=f"{r} heff")
        d = ", ".join(f"{r} {x.dist_km.iloc[0]:.0f}" for r, x in g.groupby("run", sort=False))
        ax.set_title(f"{s} {g.year.min()}-{g.year.max()} (km: {d})", fontsize=7)
    for ax in axs.flat[n:]:
        ax.axis("off")
    for ax in axs[-1]:
        ax.set_xticks(range(12)); ax.set_xticklabels([str(k) for k in order], fontsize=7)
    axs.flat[0].legend(fontsize=6)
    fig.supylabel("thickness (m), monthly climatology over matched months"); fig.supxlabel("month")
    fig.tight_layout(); fig.savefig(f"{out}/growth_curves.png", dpi=120); plt.close(fig)
    if len(amax):
        annual_max_figures(amax, runs, cols, out, plt)


def annual_max_figures(amax, runs, cols, out, plt):
    """annual_max_timeseries.png: per station, annual maximum (largest monthly mean Jan-Jul) by season, obs and runs;
    annual_max_anomalies.png: anomalies from each station's mean over its matched seasons, obs vs model, per run"""
    obs = amax.drop_duplicates(["st", "season"]).set_index(["st", "season"]).obs_max
    sts = [s for s in amax.st.unique() if amax[amax.st == s].season.nunique() >= 5]
    sts = sorted(sts, key=lambda s: -amax[amax.st == s].season.nunique())
    nc = 4; nr = int(np.ceil(len(sts) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(4.2 * nc, 2.4 * nr), sharex=True, squeeze=False)
    for ax, s in zip(axs.flat, sts):
        o = obs.loc[s].sort_index()
        full = range(o.index.min(), o.index.max() + 1)
        ax.plot(full, o.reindex(full).values, "k-o", ms=3, label="obs")
        txt = []
        for i, r in enumerate(runs):
            g = amax[(amax.run == r) & (amax.st == s)].set_index("season").sort_index()
            if len(g) == 0:
                continue
            ax.plot(full, g.mod_max.reindex(full).values, "-o", ms=2, color=cols[i], label=r)
            rr = np.corrcoef(g.obs_max, g.mod_max)[0, 1] if len(g) >= 5 else np.nan
            txt.append(f"{r} r={rr:.2f}")
        ax.set_title(f"{s}: " + ", ".join(txt), fontsize=7)
    for ax in axs.flat[len(sts):]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color="k", marker="o", ms=3)] + [Line2D([], [], color=cols[i]) for i in range(len(runs))],
               ["obs"] + runs, loc="upper center", ncol=len(runs) + 1, fontsize=8)
    fig.supylabel("annual max thickness (m), ice-only"); fig.supxlabel("season (year of spring)")
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{out}/annual_max_timeseries.png", dpi=110); plt.close(fig)

    a = amax[amax.st.isin(sts)].copy()
    a["oa"] = a.obs_max - a.groupby(["run", "st"]).obs_max.transform("mean")
    a["ma"] = a.mod_max - a.groupby(["run", "st"]).mod_max.transform("mean")
    fig, axs = plt.subplots(1, len(runs), figsize=(4.5 * len(runs), 4.3), squeeze=False)
    cmap = plt.get_cmap("tab20")
    for ax, r in zip(axs[0], runs):
        g = a[a.run == r]
        for k, s in enumerate(sts):
            x = g[g.st == s]
            if len(x):
                ax.scatter(x.oa, x.ma, s=10, color=cmap(k % 20), label=s)
        ax.axhline(0, color="0.7", lw=0.5); ax.axvline(0, color="0.7", lw=0.5)
        ax.plot([-1.2, 1.2], [-1.2, 1.2], "k-", lw=0.5); ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
        ax.set_title(f"{r}: anomalies, n={len(g)}, r={np.corrcoef(g.oa, g.ma)[0, 1]:.2f}\n"
                     f"sd obs {g.oa.std():.2f}, model {g.ma.std():.2f} m", fontsize=9)
        ax.set_xlabel("obs anomaly (m)"); ax.set_ylabel("model anomaly (m)")
    axs[0][-1].legend(fontsize=6, ncol=2, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{out}/annual_max_anomalies.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
