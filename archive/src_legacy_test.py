import pandas as pd
import os

RAW_PATH = "../data/raw/"

files = ["user_list.csv",
         "coupon_list_train.csv",
         "coupon_list_test.csv",
         "coupon_detail_train.csv",
         "coupon_area_train.csv",
         "coupon_area_test.csv",
         "prefecture_locations.csv"]

for f in files:
    df = pd.read_csv(os.path.join(RAW_PATH, f))
    print(f"{f} columns: {list(df.columns)}")
