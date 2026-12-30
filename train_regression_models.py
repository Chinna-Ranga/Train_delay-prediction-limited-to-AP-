
import pandas as pd, numpy as np, joblib
from datetime import datetime
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import ExtraTreesRegressor

FEATURES = ["train","station","trainName","prev_station_code","stnSerialNumber",
"sch_arr_min","sch_dep_min","prev_arr_delay_min","prev_dep_delay_min","distance",
"distance_from_prev_AP_station_km","day_of_week","month"]
CAT = ["train","station","trainName","prev_station_code"]
NUM = [c for c in FEATURES if c not in CAT]

def mins(s):
    t=datetime.strptime(str(s).strip(), "%I:%M %p")
    return t.hour*60+t.minute

def prep():
    return ColumnTransformer([
      ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                       ("onehot",OneHotEncoder(handle_unknown="ignore",min_frequency=5))]),CAT),
      ("num",SimpleImputer(strategy="median"),NUM)
    ])

tr=pd.read_csv("ap_train.csv")
arrival=Pipeline([("prep",prep()),("model",ExtraTreesRegressor(n_estimators=24,max_depth=16,min_samples_leaf=8,n_jobs=-1,random_state=42))])
arrival.fit(tr[FEATURES],tr["arr_delay"])
dep_target=(tr["act_dep"].map(mins)-tr["sch_dep"].map(mins))%1440
valid=(tr["dep_delay"]<=1440)&dep_target.notna()
departure=Pipeline([("prep",prep()),("model",ExtraTreesRegressor(n_estimators=24,max_depth=16,min_samples_leaf=8,n_jobs=-1,random_state=43))])
departure.fit(tr.loc[valid,FEATURES],dep_target.loc[valid])
joblib.dump({"arrival":arrival,"departure":departure,"features":FEATURES},"ap_delay_regressors.joblib",compress=3)
print("Saved ap_delay_regressors.joblib")
