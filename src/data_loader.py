import numpy as np
import pandas as pd

from utils import get_data_file, get_raw_data_file


RAW_FILES = {
    "users": "user_list.csv",
    "coupons_train": "coupon_list_train.csv",
    "coupons_test": "coupon_list_test.csv",
    "coupon_detail_train": "coupon_detail_train.csv",
    "coupon_area_train": "coupon_area_train.csv",
    "coupon_area_test": "coupon_area_test.csv",
    "prefectures": "prefecture_locations.csv",
}


def build_training_data():
    users = pd.read_csv(get_raw_data_file(RAW_FILES["users"]))
    coupons_train = pd.read_csv(get_raw_data_file(RAW_FILES["coupons_train"]))
    coupons_test = pd.read_csv(get_raw_data_file(RAW_FILES["coupons_test"]))
    coupon_detail_train = pd.read_csv(get_raw_data_file(RAW_FILES["coupon_detail_train"]))
    coupon_area_train = pd.read_csv(get_raw_data_file(RAW_FILES["coupon_area_train"]))
    coupon_area_test = pd.read_csv(get_raw_data_file(RAW_FILES["coupon_area_test"]))
    prefectures = pd.read_csv(get_raw_data_file(RAW_FILES["prefectures"]))

    coupon_area_all = pd.concat([coupon_area_train, coupon_area_test], ignore_index=True)
    coupons_all = pd.concat([coupons_train, coupons_test], ignore_index=True)

    purchases = coupon_detail_train.merge(users, on="USER_ID_hash", how="left")
    purchases = purchases.merge(coupons_all, on="COUPON_ID_hash", how="left")
    purchases = purchases.merge(
        coupon_area_all[["COUPON_ID_hash", "PREF_NAME"]],
        on="COUPON_ID_hash",
        how="left",
    )

    if "PREF_NAME" not in purchases.columns:
        purchases["PREF_NAME"] = "UNKNOWN"
    else:
        purchases["PREF_NAME"] = purchases["PREF_NAME"].fillna("UNKNOWN")

    purchases = purchases.merge(prefectures, on="PREF_NAME", how="left", suffixes=("", "_pref"))
    purchases["PURCHASED"] = 1

    n_negatives = len(purchases)
    neg_users = np.random.choice(users["USER_ID_hash"], n_negatives)
    neg_coupons = np.random.choice(coupons_all["COUPON_ID_hash"], n_negatives)
    negative_samples = pd.DataFrame({"USER_ID_hash": neg_users, "COUPON_ID_hash": neg_coupons})

    negative_samples = negative_samples.merge(users, on="USER_ID_hash", how="left")
    negative_samples = negative_samples.merge(coupons_all, on="COUPON_ID_hash", how="left")
    negative_samples = negative_samples.merge(
        coupon_area_all[["COUPON_ID_hash", "PREF_NAME"]],
        on="COUPON_ID_hash",
        how="left",
    )

    if "PREF_NAME" not in negative_samples.columns:
        negative_samples["PREF_NAME"] = "UNKNOWN"
    else:
        negative_samples["PREF_NAME"] = negative_samples["PREF_NAME"].fillna("UNKNOWN")

    negative_samples = negative_samples.merge(
        prefectures, on="PREF_NAME", how="left", suffixes=("", "_pref")
    )
    negative_samples["PURCHASED"] = 0

    train_df = pd.concat([purchases, negative_samples], ignore_index=True)
    train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)

    keep_cols = [
        "SEX_ID",
        "AGE",
        "GENRE_NAME",
        "DISCOUNT_PRICE",
        "PRICE_RATE",
        "CATALOG_PRICE",
        "USABLE_DATE_MON",
        "USABLE_DATE_TUE",
        "USABLE_DATE_WED",
        "USABLE_DATE_THU",
        "USABLE_DATE_FRI",
        "USABLE_DATE_SAT",
        "USABLE_DATE_SUN",
        "PURCHASED",
    ]
    keep_cols = [col for col in keep_cols if col in train_df.columns]
    train_df = train_df[keep_cols].dropna()

    numeric_cols = ["AGE", "DISCOUNT_PRICE", "PRICE_RATE", "CATALOG_PRICE"]
    for col in numeric_cols:
        if col in train_df.columns:
            train_df[col] = pd.to_numeric(train_df[col], errors="coerce")
    train_df = train_df.dropna()

    output_path = get_data_file("train_dataset.csv")
    train_df.to_csv(output_path, index=False)
    print("Training dataset saved at", output_path)
    print("Shape:", train_df.shape)
    print("\nPURCHASED distribution:\n", train_df["PURCHASED"].value_counts())


if __name__ == "__main__":
    build_training_data()
