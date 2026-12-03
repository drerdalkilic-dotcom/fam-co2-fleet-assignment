"""alpha for the 757-200 with OpenAP's PW2037 engine instead of its default RB211-535E4.
Delta's 757-200s are PW2037-powered (757-232/-251 airframes; one engine model on 79 of 83 registered tails)."""
from pathlib import Path
import numpy as np
import pandas as pd
from openap import FuelFlow, prop
import revision as R
import run
from fam import fuel

S = R.setup(run.load_cfg(Path("config.yaml")), "2024-05-06")
t2 = S["t2"].set_index("ac")
fm = fuel.FuelModel(["b752"], S["cfg"])
tf = fm.t["b752"]
e = prop.engine("PW2037")
tf.ff = FuelFlow("b752", eng="PW2037")
tf.ff_idle = e["ff_idl"] * tf.n_eng
tf._cache = {}
man, lookup, t100 = run.manual_inputs(S["cfg"], Path("."))
P = S["cfg"]["periods"]
s, v = pd.Timestamp(P["train_start"]), pd.Timestamp(P["valid_end"])
t = t100[(t100.year * 100 + t100.month >= s.year * 100 + s.month) & (t100.year * 100 + t100.month <= v.year * 100 + v.month)]
from fam import manual
f41 = manual.load_form41(man, S["cfg"]["carrier"], lookup, s, v)
out = fm.calibrate(t, f41.loc[["b752"]], S["price"])
print(t2.loc["b752"].to_dict())
print(out.to_string())
