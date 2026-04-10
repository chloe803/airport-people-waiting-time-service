import os
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# =========================
# 기본 설정
# =========================
st.set_page_config(
    page_title="공항 대기시간 안내 서비스",
    layout="wide",
    page_icon="🛫"
)

DATA_DIR = "data"

# =========================
# 데이터 로드
# =========================
@st.cache_data
def load_data(date):
    df = pd.read_csv(os.path.join(DATA_DIR, f"{date}.csv"))

    # 시간 변환 (10초 → HH:MM)
    df["minute"] = ((df["time_index"] - 1) // 6).astype(int)
    df["hour"] = df["minute"] // 60
    df["min"] = df["minute"] % 60
    df["time_str"] = df["hour"].astype(str).str.zfill(2) + ":" + df["min"].astype(str).str.zfill(2)

    # 오차 계산
    df["people_error"] = abs(df["num_people"] - df["pred_people"])
    df["people_error_rate"] = df["people_error"] / df["num_people"].replace(0, 1)

    df["wait_error"] = abs(df["target_wait"] - df["pred_wait"])
    df["wait_error_rate"] = df["wait_error"] / df["target_wait"].replace(0, 1)

    return df


# =========================
# 혼잡도 함수
# =========================
def get_level(wait):
    if wait < 5:
        return "🟢 여유"
    elif wait < 15:
        return "🟡 보통"
    elif wait < 30:
        return "🟠 혼잡"
    else:
        return "🔴 매우 혼잡"


# =========================
# UI 시작
# =========================
st.title("🛫 공항 대기시간 안내 서비스")
st.markdown("### XGBoost 기반 이용객 수 및 대기시간 예측")

# 날짜 선택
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
# KPI (현재 상태)
# =========================
current = df_sel.iloc[-1]

c1, c2, c3, c4 = st.columns(4)

c1.metric("📍 현재 이용객 수", f"{current['num_people']:.0f}")
c2.metric("⏱ 현재 대기시간", f"{current['target_wait']:.2f}분")

c3.metric("📊 최대 이용객 수", f"{df_sel['num_people'].max():.0f}")
c4.metric("🔥 최대 대기시간", f"{df_sel['target_wait'].max():.2f}분")

c5, c6 = st.columns(2)

c5.metric("📈 평균 대기시간", f"{df_sel['target_wait'].mean():.2f}분")
c6.metric("🚦 혼잡도", get_level(current["target_wait"]))

# =========================
# 그래프 1: 사람수
# =========================
fig1 = go.Figure()

for area in selected_areas:
    d = df[df["area"] == area].sort_values("minute")

    # 실제
    fig1.add_trace(go.Scatter(
        x=d["time_str"],
        y=d["num_people"],
        mode="lines",
        name=f"{area} 실제",
        line=dict(width=2)
    ))

    # 예측 (hover에 오차 포함)
    fig1.add_trace(go.Scatter(
        x=d["time_str"],
        y=d["pred_people"],
        mode="lines",
        name=f"{area} XGBoost 예측",
        line=dict(dash="dot", width=2),
        customdata=d[["num_people", "people_error", "people_error_rate"]],
        hovertemplate=
        "실제: %{customdata[0]:.0f}<br>"
        "예측: %{y:.2f}<br>"
        "오차: %{customdata[1]:.2f}<br>"
        "오차율: %{customdata[2]:.2%}<extra></extra>"
    ))

fig1.update_layout(
    title="📊 구역별 이용객 수 (Actual vs XGBoost)",
    hovermode="x unified",
    xaxis_title="시간",
    yaxis_title="이용객 수"
)

st.plotly_chart(fig1, use_container_width=True)

# =========================
# 그래프 2: 대기시간
# =========================
fig2 = go.Figure()

for area in selected_areas:
    d = df[df["area"] == area].sort_values("minute")

    # 실제
    fig2.add_trace(go.Scatter(
        x=d["time_str"],
        y=d["target_wait"],
        mode="lines",
        name=f"{area} 실제",
        line=dict(width=2)
    ))

    # 예측
    fig2.add_trace(go.Scatter(
        x=d["time_str"],
        y=d["pred_wait"],
        mode="lines",
        name=f"{area} XGBoost 예측",
        line=dict(dash="dot", width=2),
        customdata=d[["target_wait", "wait_error", "wait_error_rate"]],
        hovertemplate=
        "실제: %{customdata[0]:.2f}분<br>"
        "예측: %{y:.2f}분<br>"
        "오차: %{customdata[1]:.2f}분<br>"
        "오차율: %{customdata[2]:.2%}<extra></extra>"
    ))

fig2.update_layout(
    title="⏱ 구역별 대기시간 (Actual vs XGBoost)",
    hovermode="x unified",
    xaxis_title="시간",
    yaxis_title="대기시간(분)"
)

st.plotly_chart(fig2, use_container_width=True)

# =========================
# 모델 신뢰도 (하단)
# =========================

st.markdown("---")
st.markdown("### 📊 모델 예측 신뢰도")

people_mape = (abs(df_sel["num_people"] - df_sel["pred_people"]) / df_sel["num_people"].replace(0, 1)).mean() * 100
wait_mape = (abs(df_sel["target_wait"] - df_sel["pred_wait"]) / df_sel["target_wait"].replace(0, 1)).mean() * 100

c1, c2 = st.columns(2)

c1.metric("📉 이용객 수 평균 오차율", f"{people_mape:.2f}%")
c2.metric("📉 대기시간 평균 오차율", f"{wait_mape:.2f}%")

st.caption("※ 오차율은 실제값 대비 예측값의 평균 상대 오차(MAPE) 기준입니다.")
