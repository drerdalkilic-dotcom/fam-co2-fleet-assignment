"""Turn predicted or observed flight-phase durations into fuel (kg) with OpenAP."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from openap import FlightGenerator, FuelFlow, aero, prop

warnings.filterwarnings("ignore", category=RuntimeWarning)
MI_TO_KM = 1.609344


def cruise_alt_ft(dist_km, default_ft):
    return np.where(dist_km < 500, 24000, np.where(dist_km < 900, 30000, default_ft))


class TypeFuel:
    """Climb and descent fuel tabulated on a mass grid, plus cruise fuel flow."""

    def __init__(self, ac: str):
        self.ac = ac
        a = prop.aircraft(ac)
        e = prop.engine(a["engine"]["default"])
        self.oew, self.mtow = a["oew"], a["mtow"]
        self.n_eng = a["engine"]["number"]
        self.ff_idle = e["ff_idl"] * self.n_eng           # kg/s, all engines at ground idle
        try:
            self.ff = FuelFlow(ac)
        except ValueError:          # e.g. A321neo: OpenAP borrows the A320neo drag polar
            self.ff = FuelFlow(ac, use_synonym=True)
        try:
            self.fg = FlightGenerator(ac)
        except ValueError:
            self.fg = FlightGenerator(ac, use_synonym=True)
        self.default_alt_ft = round(self.fg.wrap.cruise_alt()["default"] * 1000 / aero.ft, -3)
        self.mach = self.fg.wrap.cruise_mach()["default"]
        self.masses = np.linspace(self.oew, self.mtow, 8)
        self._cache = {}

    def _profile(self, alt_ft):
        if alt_ft in self._cache:
            return self._cache[alt_ft]
        cl = self.fg.climb(dt=10, alt_cr=alt_ft)
        de = self.fg.descent(dt=10, alt_cr=alt_ft, withcr=False)
        res = {}
        for name, df in (("cl", cl), ("de", de)):
            tas, alt, vs = df.groundspeed.values, df.altitude.values, df.vertical_rate.values
            fuel = []
            for m in self.masses:
                ffv = np.asarray(self.ff.enroute(mass=m, tas=tas, alt=alt, vs=vs), dtype=float)
                bad = ~np.isfinite(ffv)          # the standing start of the take-off roll
                if bad.any():
                    ffv[bad] = self.ff.takeoff(tas=tas[bad], alt=alt[bad])
                fuel.append(np.sum(ffv) * 10)
            res[name] = (float(df.t.iloc[-1]), float(df.s.iloc[-1]), np.array(fuel))
        tas = aero.mach2tas(self.mach, alt_ft * aero.ft) / aero.kts
        ffc = np.array([float(self.ff.enroute(mass=m, tas=tas, alt=alt_ft)) for m in self.masses])
        res["cr"] = ffc
        self._cache[alt_ft] = res
        return res

    def airborne(self, t_air_s, dist_km, mass):
        """Fuel (kg) for a flight of the given airborne time, distance and take-off mass."""
        out = np.empty(len(t_air_s))
        alts = cruise_alt_ft(dist_km, self.default_alt_ft)
        for alt in np.unique(alts):
            i = alts == alt
            p = self._profile(float(alt))
            m = mass[i]
            tcl, _, fcl = p["cl"]
            tde, _, fde = p["de"]
            f_cd = np.interp(m, self.masses, fcl) + np.interp(m, self.masses, fde)
            ffc = np.interp(m, self.masses, p["cr"])
            t_cr = t_air_s[i] - tcl - tde
            out[i] = np.where(t_cr >= 0, f_cd + ffc * np.maximum(t_cr, 0),
                              f_cd * t_air_s[i] / (tcl + tde))
        return out

    def cruise_ff(self, dist_km, mass):
        alts = cruise_alt_ft(dist_km, self.default_alt_ft)
        return np.array([np.interp(m, self.masses, self._profile(float(a))["cr"]) for a, m in zip(alts, mass)])


class FuelModel:
    def __init__(self, types, cfg):
        self.t = {k: TypeFuel(k) for k in types}
        self.ph = cfg["physics"]
        self.alpha = {k: 1.0 for k in types}

    def raw_fuel(self, df: pd.DataFrame, taxi_out="taxi_out", air_time="air_time", taxi_in="taxi_in"):
        """Uncalibrated total fuel (kg). Distance in statute miles, times in minutes."""
        out = pd.Series(np.nan, index=df.index)
        for ac, g in df.groupby("ac"):
            tf = self.t[ac]
            dist_km = g.distance.values * MI_TO_KM
            t_air = g[air_time].values * 60.0
            payload = g.seats.values * g.load_factor.values * self.ph["pax_mass_kg"]
            ffc = tf.cruise_ff(dist_km, np.full(len(g), (tf.oew + tf.mtow) / 2))
            fuel = ffc * t_air                                    # first guess
            for _ in range(2):
                reserve = ffc * self.ph["reserve_minutes"] * 60
                mass = np.minimum(tf.oew + payload + fuel + reserve, tf.mtow)
                fuel = tf.airborne(t_air, dist_km, mass)
            taxi = (g[taxi_out].values + g[taxi_in].values) * 60 * tf.ff_idle
            out[g.index] = fuel + taxi
        return out

    def fuel(self, df, **kw):
        return self.raw_fuel(df, **kw) * df.ac.map(self.alpha)

    def calibrate(self, t100: pd.DataFrame, f41: pd.DataFrame, price_per_gal: float,
                  taxi_out_min=16.0, taxi_in_min=8.0) -> pd.DataFrame:
        """alpha_k = Form 41 fuel per airborne hour / OpenAP fuel per airborne hour,
        both computed over the carrier's whole network for that type (T-100 stage-length mix)."""
        t = t100[t100.ac.isin(self.t) & (t100.departures > 0)].copy()
        t["air_time"] = t.air_time / t.departures
        t["load_factor"] = (t.passengers / t.seats).clip(0.3, 1.0)
        t["seats"] = t.seats / t.departures
        t["taxi_out"], t["taxi_in"] = taxi_out_min, taxi_in_min
        t["fuel_flight"] = self.raw_fuel(t)
        kgph = {}
        for ac, g in t.groupby("ac"):
            kgph[ac] = (g.fuel_flight * g.departures).sum() / ((g.air_time * g.departures).sum() / 60)
        rows = []
        for ac in self.t:
            if ac not in f41.index:
                rows.append({"ac": ac, "alpha": 1.0, "note": "no Form 41 data"})
                continue
            r = f41.loc[ac]
            gallons = r.gallons if "gallons" in r and pd.notna(r.get("gallons")) and r.gallons > 0 \
                else r.fuel_usd / price_per_gal
            f41_kgph = gallons * self.ph["kg_per_gallon"] / r.air_hours
            self.alpha[ac] = f41_kgph / kgph[ac]
            rows.append({"ac": ac, "t100_flights": int(t[t.ac == ac].departures.sum()),
                         "openap_kg_per_air_hour": kgph[ac], "form41_kg_per_air_hour": f41_kgph,
                         "alpha": self.alpha[ac]})
        return pd.DataFrame(rows)
