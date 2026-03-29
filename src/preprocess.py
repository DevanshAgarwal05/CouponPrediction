from sklearn.preprocessing import LabelEncoder


def encode_categorical_columns(df):
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = LabelEncoder().fit_transform(df[col])
    return df


def encode_user_input(df):
    if "SEX_ID" in df.columns:
        df["SEX_ID"] = df["SEX_ID"].map({"1": 1, "2": 2}).fillna(1)
    if "GENRE_NAME" in df.columns:
        genre_map = {"Action": 0, "Romance": 1, "Comedy": 2, "Horror": 3}
        df["GENRE_NAME"] = df["GENRE_NAME"].map(genre_map).fillna(0)
    return df
