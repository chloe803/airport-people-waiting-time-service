import os
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

st.set_page_config(
    page_title="공항 대기시간 안내 서비스",
    layout="wide",
    page_icon="🛫"
)

DATA_DIR = "data"

@st.cache_data
def load_data(date):
    df = pd.read_csv(os.path.join(DATA_DIR, f"{date}.csv"))

    df["minute"] = ((df["time_index"] - 1) // 6).astype(int)
    df["hour"] = df["minute"] // 60
    df["min"] = df["minute"] % 60
    df["time_str"] = df["hour"].astype(str).str.zfill(2) + ":" + df["min"].astype(str).str.zfill(2)

    df["people_error"] = abs(df["num_people"] - df["pred_people"])
    df["people_error_rate"] = df["people_error"] / df["num_people"].replace(0, 1)

    df["wait_error"] = abs(df["target_wait"] - df["pred_wait"])
    df["wait_error_rate"] = df["wait_error"] / df["target_wait"].replace(0, 1)

    return df


# =========================
# UI
# =========================
st.title("🛫 공항 대기시간 안내 서비스")
st.markdown("### XGBoost 기반 이용객 수 및 대기시간 예측")

dates = sorted([f.replace(".csv", "") for f in os.listdir(DATA_DIR)])

col1, col2 = st.columns(2)

with col1:
    date = st.selectbox("📅 날짜 선택", dates)

df = load_data(date)

areas = sorted(df["area"].unique())

with col2:
    selected_areas = st.multiselect(
        "📍 구역 선택 (최대 5개)",
        areas,
        default=["B"]
    )

if len(selected_areas) > 5:
    st.warning("최대 5개까지만 선택 가능")
    st.stop()

df_sel = df[df["area"].isin(selected_areas)]

# =========================
# KPI
# =========================
c1, c2, c3, c4 = st.columns(4)

c1.metric("📊 최대 이용객 수", f"{df_sel['num_people'].max():.0f}")
c2.metric("🔥 최대 대기시간", f"{df_sel['target_wait'].max():.2f}분")
c3.metric("📈 평균 이용객 수", f"{df_sel['num_people'].mean():.2f}")
c4.metric("📈 평균 대기시간", f"{df_sel['target_wait'].mean():.2f}분")

# =========================
# 모델 성능
# =========================
people_mae = abs(df_sel["num_people"] - df_sel["pred_people"]).mean()
wait_mae = abs(df_sel["target_wait"] - df_sel["pred_wait"]).mean()

people_rmse = ((df_sel["num_people"] - df_sel["pred_people"])**2).mean() ** 0.5
wait_rmse = ((df_sel["target_wait"] - df_sel["pred_wait"])**2).mean() ** 0.5

people_mape = (abs(df_sel["num_people"] - df_sel["pred_people"]) / df_sel["num_people"].replace(0, 1)).mean() * 100
wait_mape = (abs(df_sel["target_wait"] - df_sel["pred_wait"]) / df_sel["target_wait"].replace(0, 1)).mean() * 100

st.markdown("### 🤖 XGBoost 모델 성능")

m1, m2, m3 = st.columns(3)
m1.metric("📉 이용객 수 MAE", f"{people_mae:.2f}")
m2.metric("📉 이용객 수 RMSE", f"{people_rmse:.2f}")
m3.metric("📉 이용객 수 MAPE", f"{people_mape:.2f}%")

m4, m5, m6 = st.columns(3)
m4.metric("📉 대기시간 MAE", f"{wait_mae:.2f}분")
m5.metric("📉 대기시간 RMSE", f"{wait_rmse:.2f}분")
m6.metric("📉 대기시간 MAPE", f"{wait_mape:.2f}%")

st.caption("""
📌 MAE: 평균 절대 오차  
📌 RMSE: 큰 오차에 민감  
📌 MAPE: 상대 오차율 (%)
""")

# =========================
# 그래프 1 (사람수)
# =========================
fig1 = go.Figure()

for area in selected_areas:
    d = df[df["area"] == area].sort_values("minute")

    fig1.add_trace(go.Scatter(
        x=d["time_str"],
        y=d["num_people"],
        mode="lines",
        name=f"{area} 실제"
    ))

    fig1.add_trace(go.Scatter(
        x=d["time_str"],
        y=d["pred_people"],
        mode="lines",
        name=f"{area} XGBoost 예측",
        line=dict(dash="dot"),
        customdata=d[["time_str", "num_people", "people_error", "people_error_rate"]],
        hovertemplate=
        "시간: %{customdata[0]}<br>"
        "실제 인원: %{customdata[1]:.0f}<br>"
        "예측 인원: %{y:.2f}<br>"
        "오차: %{customdata[2]:.2f}<br>"
        "오차율: %{customdata[3]:.2%}<extra></extra>"
    ))

fig1.update_layout(
    title="📊 이용객 수 (Actual vs XGBoost)",
    hovermode="x unified"
)

st.plotly_chart(fig1, use_container_width=True)

# =========================
# 그래프 2 (대기시간)
# =========================
fig2 = go.Figure()

for area in selected_areas:
    d = df[df["area"] == area].sort_values("minute")

    fig2.add_trace(go.Scatter(
        x=d["time_str"],
        y=d["target_wait"],
        mode="lines",
        name=f"{area} 실제"
    ))

    fig2.add_trace(go.Scatter(
        x=d["time_str"],
        y=d["pred_wait"],
        mode="lines",
        name=f"{area} XGBoost 예측",
        line=dict(dash="dot"),
        customdata=d[["time_str", "target_wait", "wait_error", "wait_error_rate"]],
        hovertemplate=
        "시간: %{customdata[0]}<br>"
        "실제 대기: %{customdata[1]:.2f}분<br>"
        "예측 대기: %{y:.2f}분<br>"
        "오차: %{customdata[2]:.2f}분<br>"
        "오차율: %{customdata[3]:.2%}<extra></extra>"
    ))

fig2.update_layout(
    title="⏱ 대기시간 (Actual vs XGBoost)",
    hovermode="x unified"
)

st.plotly_chart(fig2, use_container_width=True)
