from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model.pickle"
DATA_PATH = BASE_DIR / "cars_train_clean.csv"

st.set_page_config(page_title="Цена автомобиля", layout="wide")


@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Не найден model.pickle или cars_train_clean.csv")
    st.stop()

art = load_artifacts()
df = load_data()

model = art["model"]
scaler = art["scaler"]
ohe = art["ohe"]
medians = art["medians"]
num_features = art["num_features"]
ohe_cols = art["ohe_cols"]
feature_names = art["feature_names"]

categories = {col: list(cats) for col, cats in zip(ohe_cols, ohe.categories_)}


# предобработка
def to_number(series):
    # "23.4 kmpl" -> 23.4
    if series.dtype == object:
        series = series.str.split(" ").str[0]
    return pd.to_numeric(series, errors="coerce")


def preprocess(raw):
    data = raw.copy()
    for col in ["mileage", "engine", "max_power", "seats", "year", "km_driven"]:
        data[col] = to_number(data[col])
    for col, value in medians.items():
        data[col] = data[col].fillna(value)
    data["engine"] = data["engine"].astype(int)
    data["seats"] = data["seats"].astype(int)

    encoded = pd.DataFrame(
        ohe.transform(data[ohe_cols]),
        columns=ohe.get_feature_names_out(ohe_cols),
        index=data.index,
    )
    X = pd.concat([data[num_features], encoded], axis=1)
    X[num_features] = scaler.transform(X[num_features])
    return X[feature_names]


def predict(raw):
    prices = model.predict(preprocess(raw))
    return np.clip(prices, 0, None)  # убираем минус


st.title("Предсказание цены автомобиля")
st.caption("ДЗ 1, Ridge-регрессия")

tab_eda, tab_predict, tab_weights = st.tabs(["EDA", "Прогноз", "Веса модели"])


# eda
with tab_eda:
    st.subheader("Данные")
    st.write(f"{df.shape[0]} машин, {df.shape[1]} столбцов")
    st.dataframe(df.head(10), hide_index=True)

    st.subheader("Распределение цены")
    log_scale = st.checkbox("лог. шкала", value=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.histplot(df["selling_price"], bins=50, log_scale=log_scale, ax=ax)
    st.pyplot(fig)

    st.subheader("Цена и числовые признаки")
    numeric_cols = ["year", "km_driven", "mileage", "engine", "max_power", "seats"]
    x_col = st.selectbox("Признак", numeric_cols, index=4)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x=x_col, y="selling_price", alpha=0.3, ax=ax)
    ax.set_yscale("log")
    st.pyplot(fig)

    st.subheader("Цена по категориям")
    cat_col = st.selectbox("Категория", ["transmission", "fuel", "seller_type", "owner"])
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=df, x=cat_col, y="selling_price", ax=ax)
    ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=20)
    st.pyplot(fig)

    st.subheader("Корреляции")
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="RdBu", vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig)


# прогноз
with tab_predict:
    st.subheader("Одна машина")
    with st.form("car"):
        left, middle, right = st.columns(3)
        with left:
            year = st.number_input("Год", min_value=1980, max_value=2025, value=2015)
            km_driven = st.number_input("Пробег, км", min_value=0, max_value=3_000_000, value=60000, step=1000)
            mileage = st.number_input("Расход, kmpl", min_value=0.0, max_value=50.0, value=19.4)
        with middle:
            engine = st.number_input("Двигатель, CC", min_value=600, max_value=7000, value=1248)
            max_power = st.number_input("Мощность, bhp", min_value=30.0, max_value=600.0, value=82.0)
            seats = st.selectbox("Мест", categories["seats"], index=categories["seats"].index(5))
        with right:
            fuel = st.selectbox("Топливо", categories["fuel"], index=categories["fuel"].index("Diesel"))
            seller_type = st.selectbox("Продавец", categories["seller_type"],
                                       index=categories["seller_type"].index("Individual"))
            transmission = st.selectbox("Коробка", categories["transmission"],
                                        index=categories["transmission"].index("Manual"))
            owner = st.selectbox("Владелец", categories["owner"], index=categories["owner"].index("First Owner"))
        submitted = st.form_submit_button("Предсказать")

    if submitted:
        car = pd.DataFrame([{
            "year": year, "km_driven": km_driven, "mileage": mileage, "engine": engine,
            "max_power": max_power, "seats": seats, "fuel": fuel, "seller_type": seller_type,
            "transmission": transmission, "owner": owner,
        }])
        price = predict(car)[0]
        st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))

    st.subheader("Прогноз по файлу")
    uploaded = st.file_uploader("CSV в формате cars_test.csv", type="csv")
    if uploaded is None:
        st.info("Нужные столбцы: " + ", ".join(num_features + ohe_cols))
    else:
        batch = pd.read_csv(uploaded)
        missing = [col for col in num_features + ohe_cols if col not in batch.columns]
        if missing:
            st.error(f"Нет столбцов: {', '.join(missing)}")
        else:
            result = batch.copy()
            result["predicted_price"] = predict(batch).round(0)

            # бизнес-метрика
            if "selling_price" in batch.columns:
                error = (result["predicted_price"] - batch["selling_price"]).abs() / batch["selling_price"]
                st.metric("Ошибка ≤ 10%", f"{(error <= 0.1).mean():.1%}")

            st.dataframe(result, hide_index=True)
            st.download_button(
                "Скачать прогнозы",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                on_click="ignore",
            )


# веса
with tab_weights:
    st.subheader("Коэффициенты Ridge")
    st.caption("числовые признаки стандартизованы, категории считаются относительно первой (drop='first')")

    coefs = pd.Series(model.coef_, index=feature_names)
    top_n = st.slider("Сколько признаков показать", 5, len(coefs), len(coefs))
    shown = coefs.reindex(coefs.abs().sort_values(ascending=False).index[:top_n]).sort_values()

    fig, ax = plt.subplots(figsize=(8, 0.35 * top_n + 1))
    colors = ["#c0392b" if v < 0 else "#2e86c1" for v in shown]
    ax.barh(shown.index, shown.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("вес")
    st.pyplot(fig)

    st.write(f"intercept: {model.intercept_:,.0f}".replace(",", " "))
    st.dataframe(coefs.sort_values().rename("вес").to_frame(), width="stretch")
