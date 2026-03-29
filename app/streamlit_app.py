import os
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from predict import CouponPredictor, RESULTS_CSV_PATH  # noqa: E402

load_error = None
predictor = None
try:
    predictor = CouponPredictor()
except Exception as exc:
    load_error = str(exc)


def predict_purchase(user_data, epsilon=1e-4, adjust=True):
    if predictor is None:
        raise RuntimeError("Model artifacts are not available. Run training first.")
    return predictor.predict_purchase(user_data, epsilon=epsilon, adjust=adjust)


st.set_page_config(page_title="🎟️ Coupon Predictor Dashboard", layout="wide")
st.title("🎉 Unreal Coupon Usage Prediction Dashboard")

if load_error:
    st.error(f"Model loading failed: {load_error}")
    st.info("Run `python src/train.py` to generate required model artifacts in `models/`.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🎯 Custom Prediction", "👥 Example Users",
    "📈 Analytics", "🏆 Model Comparison"
])

np.random.seed(42)
example_users = []

for _ in range(100):
    user = {
        "SEX_ID": np.random.choice([1, 2]),
        "AGE": np.random.randint(18, 70),
        "GENRE_NAME": np.random.choice(["Action", "Romance", "Comedy", "Horror"]),
        "DISCOUNT_PRICE": np.random.randint(10, 200),
        "PRICE_RATE": np.random.randint(50, 100),
        "CATALOG_PRICE": np.random.randint(100, 800),
        "USABLE_DATE_MON": np.random.choice([0, 1]),
        "USABLE_DATE_TUE": np.random.choice([0, 1]),
        "USABLE_DATE_WED": np.random.choice([0, 1]),
        "USABLE_DATE_THU": np.random.choice([0, 1]),
        "USABLE_DATE_FRI": np.random.choice([0, 1]),
        "USABLE_DATE_SAT": np.random.choice([0, 1]),
        "USABLE_DATE_SUN": np.random.choice([0, 1])
    }
    example_users.append(user)

example_users[0]["SEX_ID"] = 1
example_users[0]["AGE"] = 30
example_users[0]["GENRE_NAME"] = "Comedy"
example_users[0]["DISCOUNT_PRICE"] = 50
example_users[0]["PRICE_RATE"] = 70
example_users[0]["CATALOG_PRICE"] = 500

if "df_results" not in st.session_state:
    results = []
    for i, user in enumerate(example_users):
        adjust = False if i == 0 else True
        pred, prob = predict_purchase(user, adjust=adjust)
        results.append({**user, "Used": "✅ Used" if pred == 1 else "❌ Not Used", "Probability": prob})
    st.session_state.df_results = pd.DataFrame(results)

df_results = st.session_state.df_results.copy()

with tab1:
    st.subheader("📌 Key Metrics")
    total_users = len(df_results)
    used_count = df_results["Used"].value_counts().get("✅ Used", 0)
    avg_prob = df_results["Probability"].mean()
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Users", total_users)
    col2.metric("Coupons Used", used_count, delta=f"{used_count / total_users * 100:.1f}%")
    col3.metric("Average Usage Probability", f"{avg_prob * 100:.2f}%", delta=None)

    st.subheader("📊 Age Distribution")
    age_hist = alt.Chart(df_results).mark_bar(color="#4CAF50").encode(
        x=alt.X('AGE:O', title='Age'),
        y=alt.Y('count()', title='Count'),
        tooltip=['AGE', 'count()']
    )
    st.altair_chart(age_hist, use_container_width=True)

with tab2:
    st.subheader("Enter Custom User Details")
    sex = st.selectbox("Sex", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")
    age = st.slider("Age", 18, 70, 30)
    genre = st.selectbox("Genre", ["Action", "Romance", "Comedy", "Horror"])
    discount = st.number_input("Discount Price", 10, 200, 50)
    price_rate = st.number_input("Price Rate", 50, 100, 70)
    catalog_price = st.number_input("Catalog Price", 100, 800, 500)
    usable_mon = st.checkbox("Usable Monday")
    usable_tue = st.checkbox("Usable Tuesday")
    usable_wed = st.checkbox("Usable Wednesday")
    usable_thu = st.checkbox("Usable Thursday")
    usable_fri = st.checkbox("Usable Friday")
    usable_sat = st.checkbox("Usable Saturday")
    usable_sun = st.checkbox("Usable Sunday")

    user_input = {
        "SEX_ID": sex,
        "AGE": age,
        "GENRE_NAME": genre,
        "DISCOUNT_PRICE": discount,
        "PRICE_RATE": price_rate,
        "CATALOG_PRICE": catalog_price,
        "USABLE_DATE_MON": int(usable_mon),
        "USABLE_DATE_TUE": int(usable_tue),
        "USABLE_DATE_WED": int(usable_wed),
        "USABLE_DATE_THU": int(usable_thu),
        "USABLE_DATE_FRI": int(usable_fri),
        "USABLE_DATE_SAT": int(usable_sat),
        "USABLE_DATE_SUN": int(usable_sun)
    }

    st.json(user_input)
    if st.button("Predict Custom User"):
        pred, prob = predict_purchase(user_input)
        result = "✅ Used" if pred == 1 else "❌ Not Used"
        st.metric("Prediction Result", result)
        st.progress(int(prob * 100))
        st.write(f"Probability: {prob * 100:.2f}%")
        custom_df = pd.DataFrame([{**user_input, "Used": result, "Probability": prob}])
        st.session_state.df_results = pd.concat([st.session_state.df_results, custom_df], ignore_index=True)

with tab3:
    st.subheader("Example Users Predictions")
    sex_filter = st.multiselect("Filter by Sex", options=[1, 2], format_func=lambda x: "Male" if x == 1 else "Female", default=[1, 2])
    genre_filter = st.multiselect("Filter by Genre", options=["Action", "Romance", "Comedy", "Horror"], default=["Action", "Romance", "Comedy", "Horror"])
    filtered_df = st.session_state.df_results[
        st.session_state.df_results["SEX_ID"].isin(sex_filter) &
        st.session_state.df_results["GENRE_NAME"].isin(genre_filter)
    ]
    st.dataframe(filtered_df)

with tab4:
    st.subheader("Probability Analysis")
    genre_chart = alt.Chart(filtered_df).mark_bar().encode(
        x='GENRE_NAME:N',
        y='Probability:Q',
        color='Used',
        tooltip=['AGE', 'SEX_ID', 'GENRE_NAME', 'DISCOUNT_PRICE', 'PRICE_RATE', 'CATALOG_PRICE',
                 'USABLE_DATE_MON', 'USABLE_DATE_TUE', 'USABLE_DATE_WED', 'USABLE_DATE_THU',
                 'USABLE_DATE_FRI', 'USABLE_DATE_SAT', 'USABLE_DATE_SUN', 'Probability', 'Used']
    )
    st.altair_chart(genre_chart, use_container_width=True)

    scatter = alt.Chart(filtered_df).mark_circle(size=100, opacity=0.6).encode(
        x='DISCOUNT_PRICE:Q',
        y='Probability:Q',
        color='Used',
        tooltip=['AGE', 'SEX_ID', 'GENRE_NAME', 'DISCOUNT_PRICE', 'PRICE_RATE', 'CATALOG_PRICE',
                 'USABLE_DATE_MON', 'USABLE_DATE_TUE', 'USABLE_DATE_WED', 'USABLE_DATE_THU',
                 'USABLE_DATE_FRI', 'USABLE_DATE_SAT', 'USABLE_DATE_SUN', 'Probability', 'Used']
    )
    st.altair_chart(scatter, use_container_width=True)

with tab5:
    st.subheader("Comparison of All Algorithms")

    if os.path.exists(RESULTS_CSV_PATH):
        comp_df = pd.read_csv(RESULTS_CSV_PATH, index_col=0)

        max_acc = comp_df["Accuracy"].max()
        min_acc = comp_df["Accuracy"].min()

        best_rows = comp_df[comp_df["Accuracy"] == max_acc]
        worst_rows = comp_df[comp_df["Accuracy"] == min_acc]

        st.write("📌 Full Comparison Table")
        st.dataframe(comp_df)

        st.write("🏆 Best Model(s)")
        st.dataframe(best_rows)

        st.write("⚠️ Worst Model(s)")
        st.dataframe(worst_rows)

        epoch_filter = st.multiselect("Filter by Epochs", options=sorted(comp_df["Epochs"].unique()), default=sorted(comp_df["Epochs"].unique()))
        filtered_comp = comp_df[comp_df["Epochs"].isin(epoch_filter)]

        bar = alt.Chart(filtered_comp).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
            x=alt.X("Model:N", sort="-y"),
            y=alt.Y("Accuracy:Q"),
            color="Model:N",
            tooltip=["Model", "Optimizer", "Activation", "Epochs", "Accuracy"]
        )
        st.altair_chart(bar, use_container_width=True)

    else:
        st.warning("No results found. Run training to generate experiment_comparison_epochs.csv")
