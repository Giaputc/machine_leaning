"""Dashboard Streamlit tổng quan cho dự án Pin + PV + RL.

Chạy local (từ thư mục gốc repo):
    streamlit run dashboard/app.py
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "hourly.csv"
RESULTS = ROOT / "results"
LEARNING_CURVE = ROOT / "report" / "figures" / "learning_curves.png"

ALGO_LABELS = {
    "custom_ppo": "PPO tự cài",
    "ppo": "PPO/SB3",
    "sac": "SAC/SB3",
    "residual_ppo": "PPO residual",
    "bc_ppo": "PPO + BC",
}
BASELINE_LABELS = {
    "no_battery": "Không pin",
    "rule": "Quy tắc kinh nghiệm",
    "mpc_forecast": "MPC dự báo",
    "mpc_perfect": "MPC biết trước",
    "lp_oracle": "LP Oracle",
}
RL_FILES = {
    "custom_ppo": "custom_ppo_metrics.csv",
    "ppo": "ppo_metrics.csv",
    "sac": "sac_metrics.csv",
    "residual_ppo": "residual_ppo_metrics.csv",
    "bc_ppo": "bc_ppo_metrics.csv",
}
TYPE_COLORS = {
    "RL": "#0f766e",
    "Baseline": "#64748b",
    "Oracle": "#d97706",
}
PERTURB_LABELS = {
    "pv_hat_permute": "Đảo PV dự báo",
    "pv_hat_mask": "Che PV dự báo",
    "load_hat_permute": "Đảo phụ tải dự báo",
    "load_hat_mask": "Che phụ tải dự báo",
}

st.set_page_config(
    page_title="PV + Battery RL | Tổng quan",
    page_icon="🔋",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Load dữ liệu
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_hourly() -> pd.DataFrame | None:
    if not DATA_PATH.exists():
        return None
    df = pd.read_csv(DATA_PATH)
    df = df.rename(columns={df.columns[0]: "hour"})
    df["hour"] = pd.to_datetime(df["hour"])
    return df.set_index("hour").sort_index()


@st.cache_data(show_spinner=False)
def load_baselines() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "baselines_metrics.csv")
    return df.rename(columns={df.columns[0]: "algo"})


@st.cache_data(show_spinner=False)
def load_rl() -> pd.DataFrame:
    frames = []
    for algo, filename in RL_FILES.items():
        path = RESULTS / filename
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if "seed" not in df.columns:
            df = df.rename(columns={df.columns[0]: "seed"})
        df["algo"] = algo
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


@st.cache_data(show_spinner=False)
def load_robustness() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "robustness_summary.csv")


@st.cache_data(show_spinner=False)
def load_importance() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "importance.csv")


@st.cache_data(show_spinner=False)
def load_diagnose() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "diagnose_policy.csv")


# ---------------------------------------------------------------------------
# Tổng hợp kết quả
# ---------------------------------------------------------------------------
def build_summary(base: pd.DataFrame, rl: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in base.iterrows():
        rows.append(
            {
                "algo": r["algo"],
                "label": BASELINE_LABELS.get(r["algo"], r["algo"]),
                "type": "Oracle" if r["algo"] == "lp_oracle" else "Baseline",
                "adj_cost": float(r["adj_cost"]),
                "adj_cost_std": 0.0,
                "saving": float(r["saving_ratio_vs_LP"]),
                "saving_std": 0.0,
                "self_consumption": float(r["self_consumption"]),
                "cycles": float(r["cycles"]),
            }
        )

    agg = (
        rl.groupby("algo")
        .agg(
            adj_cost=("adj_cost", "mean"),
            adj_cost_std=("adj_cost", "std"),
            saving=("saving_ratio_vs_LP", "mean"),
            saving_std=("saving_ratio_vs_LP", "std"),
            self_consumption=("self_consumption", "mean"),
            cycles=("cycles", "mean"),
        )
        .reset_index()
    )
    for _, r in agg.iterrows():
        rows.append(
            {
                "algo": r["algo"],
                "label": ALGO_LABELS.get(r["algo"], r["algo"]),
                "type": "RL",
                "adj_cost": float(r["adj_cost"]),
                "adj_cost_std": float(r["adj_cost_std"]),
                "saving": float(r["saving"]),
                "saving_std": float(r["saving_std"]),
                "self_consumption": float(r["self_consumption"]),
                "cycles": float(r["cycles"]),
            }
        )
    return pd.DataFrame(rows)


def fmt_cost(x: float) -> str:
    return f"{x / 1e8:.3f} × 10⁸ đ"


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def date_bounds(value, default_start: date, default_end: date) -> tuple[date, date]:
    """Chuẩn hoá giá trị st.date_input (1 ngày, 2 ngày, hoặc rỗng)."""
    if isinstance(value, (tuple, list)):
        if len(value) == 2:
            return value[0], value[1]
        if len(value) == 1:
            return value[0], value[0]
        return default_start, default_end
    return value, value


# ---------------------------------------------------------------------------
# Mô phỏng rule-based đơn giản
# ---------------------------------------------------------------------------
@dataclass
class BatteryCfg:
    E: float = 300.0
    P: float = 100.0
    eta_c: float = 0.95
    eta_d: float = 0.95
    kappa: float = 500.0
    dt: float = 1.0
    smin_frac: float = 0.10
    smax_frac: float = 0.90
    s0_frac: float = 0.50

    @property
    def smin(self) -> float:
        return self.smin_frac * self.E

    @property
    def smax(self) -> float:
        return self.smax_frac * self.E

    @property
    def s0(self) -> float:
        return self.s0_frac * self.E


def battery_step(s: float, p_cmd: float, b: BatteryCfg) -> tuple[float, float]:
    p = float(np.clip(p_cmd, -b.P, b.P))
    if p > 0:
        p = min(p, (b.smax - s) / (b.eta_c * b.dt))
        s2 = s + b.eta_c * p * b.dt
    else:
        p = max(p, -(s - b.smin) * b.eta_d / b.dt)
        s2 = s + p * b.dt / b.eta_d
    return p, s2


def run_rule_sim(df: pd.DataFrame, b: BatteryCfg) -> dict:
    prices = df["price"].values
    pmin, pmax, pmed = prices.min(), prices.max(), np.median(prices)
    lo, hi = 0.5 * (pmin + pmed), 0.5 * (pmed + pmax)

    s = b.s0
    powers, socs, costs = [], [], []
    for row in df.itertuples():
        net = row.load - row.pv
        if net < 0:
            cmd = -net
        elif row.price >= hi:
            cmd = -min(net, b.P)
        elif row.price <= lo:
            cmd = b.P
        else:
            cmd = 0.0

        p, s = battery_step(s, cmd, b)
        net_after = row.load - row.pv + p
        imp = max(net_after, 0.0)
        exp = max(-net_after, 0.0)
        cost = (row.price * imp - row.sell * exp + b.kappa * abs(p)) * b.dt
        powers.append(p)
        socs.append(s)
        costs.append(cost)

    p = np.asarray(powers)
    s_final = float(socs[-1])
    v_term = float(df["price"].mean())
    cost = float(np.sum(costs))
    adj = cost - v_term * (s_final - b.s0)
    return {
        "p": p,
        "soc": np.asarray(socs),
        "cost": cost,
        "adj_cost": adj,
        "cycles": float(np.abs(p).sum() * b.dt / (2 * b.E)),
    }


def run_no_battery(df: pd.DataFrame, b: BatteryCfg) -> dict:
    net = df["load"].values - df["pv"].values
    imp = np.maximum(net, 0.0)
    exp = np.maximum(-net, 0.0)
    cost = float((df["price"].values * imp - df["sell"].values * exp).sum() * b.dt)
    return {"cost": cost, "adj_cost": cost, "cycles": 0.0}


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def saving_bar_chart(summary: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(summary)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "saving:Q",
                title="Tỷ lệ tiết kiệm so với LP",
                axis=alt.Axis(format="%"),
            ),
            y=alt.Y("label:N", sort="-x", title=None),
            color=alt.Color(
                "type:N",
                scale=alt.Scale(
                    domain=["RL", "Baseline", "Oracle"],
                    range=[TYPE_COLORS["RL"], TYPE_COLORS["Baseline"], TYPE_COLORS["Oracle"]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Phương pháp"),
                alt.Tooltip("saving:Q", title="Tiết kiệm", format=".1%"),
                alt.Tooltip("adj_cost:Q", title="adj_cost", format=".3e"),
                alt.Tooltip("cycles:Q", title="Chu kỳ", format=".1f"),
            ],
        )
        .properties(height=max(300, 27 * len(summary)))
    )


def seed_scatter_chart(rl: pd.DataFrame, rule_cost: float) -> alt.Chart:
    d = rl[["algo", "seed", "adj_cost"]].copy()
    d["label"] = d["algo"].map(ALGO_LABELS)
    order = [ALGO_LABELS[a] for a in RL_FILES if a in set(d["algo"])]
    base = (
        alt.Chart(d)
        .mark_circle(size=90, opacity=0.82)
        .encode(
            x=alt.X("label:N", sort=order, title=None),
            y=alt.Y("adj_cost:Q", title="Chi phí hiệu chỉnh (đ)"),
            color=alt.Color("label:N", legend=None),
            tooltip=[
                alt.Tooltip("label:N", title="Tác tử"),
                alt.Tooltip("seed:Q", title="Seed"),
                alt.Tooltip("adj_cost:Q", title="adj_cost", format=".3e"),
            ],
        )
    )
    line = (
        alt.Chart(pd.DataFrame({"y": [rule_cost]}))
        .mark_rule(color="#dc2626", strokeDash=[5, 5])
        .encode(y="y:Q")
    )
    return (base + line).properties(height=330)


def robustness_chart(rob: pd.DataFrame, kind: str) -> alt.Chart | None:
    d = rob.copy()
    d["algo_label"] = d["algo"].map(ALGO_LABELS)

    if kind == "pv":
        d = d[d["scenario"].str.startswith("sigma=")].copy()
        d["x"] = d["scenario"].str.extract(r"=([0-9.]+)", expand=False).astype(float)
        x_title = "Độ lệch chuẩn nhiễu PV"
    elif kind == "load":
        d = d[d["scenario"].str.startswith("load_sigma=")].copy()
        d["x"] = d["scenario"].str.extract(r"=([0-9.]+)", expand=False).astype(float)
        x_title = "Độ lệch chuẩn nhiễu phụ tải"
    else:
        d = d[d["scenario"] == "tariff_2026_zero_shot"].copy()
        if d.empty:
            return None
        chart = (
            alt.Chart(d)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("algo_label:N", sort="-y", title=None),
                y=alt.Y("saving_mean:Q", title="Tỷ lệ tiết kiệm so với LP"),
                color=alt.Color("algo_label:N", legend=None),
                tooltip=[
                    alt.Tooltip("algo_label:N", title="Tác tử"),
                    alt.Tooltip("saving_mean:Q", title="Tiết kiệm TB", format=".1%"),
                    alt.Tooltip("saving_ci_low:Q", title="CI thấp", format=".1%"),
                    alt.Tooltip("saving_ci_high:Q", title="CI cao", format=".1%"),
                ],
            )
            .properties(height=340)
        )
        return chart

    if d.empty:
        return None

    base = alt.Chart(d).encode(
        x=alt.X("x:Q", title=x_title),
        color=alt.Color("algo_label:N", title="Tác tử"),
    )
    band = base.mark_area(opacity=0.12).encode(
        y=alt.Y("saving_ci_low:Q", title="Tỷ lệ tiết kiệm so với LP"),
        y2="saving_ci_high:Q",
    )
    line = base.mark_line(point=True).encode(y="saving_mean:Q")
    return (band + line).properties(height=360)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🔋 Pin + PV + Học tăng cường — Dashboard tổng quan")
    st.caption(
        "Đề tài 15: tối ưu chính sách có miền tin cậy (TRPO/PPO/Actor–Critic) "
        "cho điều khiển pin lưu trữ kết hợp PV mái nhà theo biểu giá TOU."
    )

    hourly = load_hourly()
    if hourly is None:
        st.error(f"Không tìm thấy dữ liệu: {DATA_PATH}")
        st.stop()

    base = load_baselines()
    rl = load_rl()
    summary = build_summary(base, rl)

    rule_row = base.loc[base["algo"] == "rule"].iloc[0]
    mpc_row = base.loc[base["algo"] == "mpc_forecast"].iloc[0]
    rl_summary = summary[summary["type"] == "RL"].sort_values("adj_cost")
    best_rl = rl_summary.iloc[0]
    gap_pct = (best_rl["adj_cost"] - rule_row["adj_cost"]) / rule_row["adj_cost"] * 100

    st.sidebar.title("🔋 PV + Battery RL")
    st.sidebar.markdown(
        "Dashboard đọc trực tiếp kết quả đã huấn luyện trong `results/` và dữ liệu "
        "theo giờ trong `data/processed/`."
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Nguồn dữ liệu**\n\n"
        "- CU-BEMS (phụ tải 2018–2019)\n"
        "- Open-Meteo (bức xạ, nhiệt độ)\n"
        "- Biểu giá EVN QĐ 4495 / QĐ 648"
    )
    st.sidebar.caption("Dữ liệu báo cáo: 2018-07-01 → 2019-12-31.")

    tabs = st.tabs(
        [
            "Tổng quan",
            "Dữ liệu & biểu giá",
            "So sánh phương pháp",
            "Học & độ bền",
            "Mô phỏng nhanh",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Tổng quan
    # ------------------------------------------------------------------
    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "PPO residual (tốt nhất RL)",
            fmt_cost(best_rl["adj_cost"]),
            f"{fmt_pct(best_rl['saving'])} so với LP",
        )
        c2.metric(
            "Quy tắc kinh nghiệm",
            fmt_cost(rule_row["adj_cost"]),
            f"{fmt_pct(rule_row['saving_ratio_vs_LP'])} so với LP",
            delta_color="off",
        )
        c3.metric(
            "MPC dự báo",
            fmt_cost(mpc_row["adj_cost"]),
            f"{fmt_pct(mpc_row['saving_ratio_vs_LP'])} so với LP",
            delta_color="off",
        )
        c4.metric(
            "Khoảng cách residual vs rule",
            f"{gap_pct:+.2f}%",
            "chi phí cao hơn rule",
            delta_color="inverse",
        )

        st.markdown("### Kết luận nhanh")
        st.markdown(
            f"""
- **PPO residual** là tác tử RL tốt nhất: `adj_cost ≈ {fmt_cost(best_rl['adj_cost'])}`,
  tiết kiệm **{fmt_pct(best_rl['saving'])}** so với LP oracle.
- Tác tử này **vượt MPC dự báo** và chỉ còn cách rule khoảng
  **{gap_pct:.2f}%** — tức là gần như bắt kịp rule.
- **RL thuần** (PPO/SAC/custom PPO) chưa ổn định bằng residual/BC; các seed yếu
  thường rơi vào nghiệm biên SoC.
- Điểm mạnh của residual/BC đến từ **rule prior**, không phải khả năng khai thác
  dự báo tốt hơn rule.
"""
        )

        st.markdown("### Bức tranh tổng thể")
        st.altair_chart(saving_bar_chart(summary), width="stretch")
        st.caption(
            "Tỷ lệ tiết kiệm = (adj_cost không pin − adj_cost phương pháp) / "
            "(adj_cost không pin − adj_cost LP). LP Oracle là cận dưới."
        )

        if LEARNING_CURVE.exists():
            st.markdown("### Đường cong học")
            st.image(str(LEARNING_CURVE), width="stretch")

    # ------------------------------------------------------------------
    # Tab 2: Dữ liệu & biểu giá
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Dữ liệu theo giờ")
        min_d, max_d = hourly.index.min().date(), hourly.index.max().date()
        default_start = max(min_d, date(2018, 7, 1))
        default_end = min(max_d, date(2018, 7, 7))
        picked = st.date_input(
            "Chọn khoảng thời gian",
            value=(default_start, default_end),
            min_value=min_d,
            max_value=max_d,
        )
        start, end = date_bounds(picked, default_start, default_end)

        view = hourly.loc[str(start) : f"{end} 23:59:59"]
        if view.empty:
            st.warning("Khoảng đã chọn không có dữ liệu.")
        else:
            a, b, c, d = st.columns(4)
            a.metric("Số giờ", f"{len(view):,}")
            b.metric("Phụ tải TB", f"{view['load'].mean():.1f} kW")
            c.metric("PV TB", f"{view['pv'].mean():.1f} kW")
            d.metric("Giá TB", f"{view['price'].mean():,.0f} đ/kWh")

            st.markdown("**Phụ tải và PV**")
            st.line_chart(view[["load", "pv"]], height=280)
            st.markdown("**Giá điện TOU**")
            st.area_chart(view[["price"]], height=190)

            profile = (
                view.assign(hour_of_day=view.index.hour)
                .groupby("hour_of_day", as_index=False)[["load", "pv", "price"]]
                .mean()
            )
            st.markdown("**Phụ tải/PV trung bình theo giờ**")
            st.line_chart(
                profile.set_index("hour_of_day")[["load", "pv"]],
                height=220,
            )
            st.markdown("**Giá điện trung bình theo giờ**")
            price_chart = (
                alt.Chart(profile)
                .mark_bar(color="#f59e0b", opacity=0.75)
                .encode(
                    x=alt.X("hour_of_day:O", title="Giờ"),
                    y=alt.Y("price:Q", title="đ/kWh"),
                    tooltip=[
                        alt.Tooltip("hour_of_day:O", title="Giờ"),
                        alt.Tooltip("price:Q", title="Giá TB", format=",.0f"),
                    ],
                )
                .properties(height=240)
            )
            st.altair_chart(price_chart, width="stretch")

        st.info(
            "Dữ liệu đã qua xử lý: phụ tải CU-BEMS, PV từ Open-Meteo, dự báo load/PV "
            "và biểu giá EVN theo ngày. `--synthetic` không được dùng cho kết quả báo cáo."
        )

    # ------------------------------------------------------------------
    # Tab 3: So sánh phương pháp
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("So sánh chi phí hiệu chỉnh")
        show = summary.copy()
        show["cost"] = show.apply(
            lambda r: fmt_cost(r["adj_cost"])
            + (
                f" ± {r['adj_cost_std'] / 1e8:.3f} × 10⁸"
                if r["adj_cost_std"] > 0
                else ""
            ),
            axis=1,
        )
        show["saving"] = show["saving"].map(fmt_pct)
        show["self_consumption"] = show["self_consumption"].map(fmt_pct)
        show["cycles"] = show["cycles"].map(lambda x: f"{x:.1f}")
        table = show[["label", "type", "cost", "saving", "self_consumption", "cycles"]]
        table.columns = ["Phương pháp", "Loại", "adj_cost", "Tiết kiệm/LP", "Tự tiêu thụ", "Chu kỳ"]
        st.dataframe(table, hide_index=True, width="stretch")

        st.markdown("**Tỷ lệ tiết kiệm so với LP**")
        st.altair_chart(saving_bar_chart(summary), width="stretch")

        st.markdown("**Phân tán theo seed**")
        st.altair_chart(
            seed_scatter_chart(rl, float(rule_row["adj_cost"])),
            width="stretch",
        )
        st.caption("Đường đỏ đứt nét là mức chi phí của rule; thấp hơn là tốt hơn.")

        st.markdown("**Phân rã chi phí của một tác tử**")
        diag = load_diagnose()
        diag_choices = [a for a in ["residual_ppo", "bc_ppo", "ppo", "custom_ppo", "sac"] if a in set(diag["algo"])]
        diag_choices += [a for a in ["rule", "mpc_forecast", "lp_oracle", "no_battery"] if a in set(diag["algo"])]
        picked_algo = st.selectbox(
            "Chọn phương pháp",
            options=diag_choices,
            format_func=lambda x: ALGO_LABELS.get(x, BASELINE_LABELS.get(x, x)),
        )
        d = diag[diag["algo"] == picked_algo]
        comp = d[["energy_cost", "deg_cost", "terminal_adj"]].mean()
        comp_df = pd.DataFrame(
            {
                "Thành phần": ["Chi phí năng lượng", "Hao mòn pin", "Điều chỉnh SoC cuối"],
                "Giá trị": [comp["energy_cost"], comp["deg_cost"], comp["terminal_adj"]],
            }
        )
        st.bar_chart(comp_df.set_index("Thành phần"), height=220)
        st.caption("Giá trị âm của điều chỉnh SoC cuối nghĩa là pin còn dư năng lượng cuối kỳ.")

    # ------------------------------------------------------------------
    # Tab 4: Học & độ bền
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Đường cong học")
        if LEARNING_CURVE.exists():
            st.image(str(LEARNING_CURVE), width="stretch")
        else:
            st.warning("Chưa có `report/figures/learning_curves.png`.")

        st.subheader("Độ bền")
        rob = load_robustness()
        kind = st.radio(
            "Kịch bản",
            options=["pv", "load", "tariff"],
            format_func=lambda x: {
                "pv": "Nhiễu PV",
                "load": "Nhiễu phụ tải dự báo",
                "tariff": "Đổi biểu giá 2026 (zero-shot)",
            }[x],
            horizontal=True,
        )
        chart = robustness_chart(rob, kind)
        if chart is None:
            st.warning("Không có dữ liệu cho kịch bản này.")
        else:
            st.altair_chart(chart, width="stretch")
            if kind != "tariff":
                st.caption("Dải mờ là khoảng tin cậy 95% theo seed.")

        st.subheader("Tầm quan trọng của dự báo")
        imp = load_importance()
        algo = st.selectbox(
            "Tác tử",
            options=sorted(imp["algo"].unique()),
            format_func=lambda x: ALGO_LABELS.get(x, x),
            key="importance_algo",
        )
        d = imp[(imp["algo"] == algo) & (imp["perturbation"] != "baseline")].copy()
        if d.empty:
            st.info("Không có dữ liệu importance cho tác tử này.")
        else:
            agg = (
                d.groupby("perturbation", as_index=False)
                .agg(delta=("delta_cost_pct", "mean"))
            )
            agg["label"] = agg["perturbation"].map(PERTURB_LABELS)
            chart = (
                alt.Chart(agg)
                .mark_bar(color="#dc2626")
                .encode(
                    x=alt.X("delta:Q", title="Thay đổi chi phí (%)"),
                    y=alt.Y("label:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("label:N", title="Nhiễu"),
                        alt.Tooltip("delta:Q", title="Δ chi phí (%)", format=".2f"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(chart, width="stretch")
            st.caption(
                "Permutation/masking cho thấy tác tử phụ thuộc vào tín hiệu dự báo nào."
            )

    # ------------------------------------------------------------------
    # Tab 5: Mô phỏng nhanh
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Mô phỏng rule-based theo khoảng thời gian")
        st.caption(
            "Đây là mô phỏng quy tắc kinh nghiệm (rule) để xem trực quan, "
            "không phải model RL đã huấn luyện."
        )

        c1, c2, c3, c4 = st.columns(4)
        E = c1.slider("Dung lượng E (kWh)", 100, 600, 300, 25)
        P = c2.slider("Công suất P (kW)", 20, 200, 100, 10)
        eta = c3.slider("Hiệu suất sạc/xả", 0.80, 1.00, 0.95, 0.01)
        kappa = c4.slider("Hao mòn κ (đ/kWh)", 0, 2000, 500, 50)

        sim_start = st.date_input(
            "Khoảng mô phỏng",
            value=(date(2019, 7, 1), date(2019, 7, 7)),
            min_value=hourly.index.min().date(),
            max_value=hourly.index.max().date(),
            key="sim_dates",
        )
        s0, s1 = date_bounds(sim_start, date(2019, 7, 1), date(2019, 7, 7))
        sim_df = hourly.loc[str(s0) : f"{s1} 23:59:59"]
        if sim_df.empty:
            st.warning("Khoảng đã chọn không có dữ liệu.")
        else:
            b = BatteryCfg(E=E, P=P, eta_c=eta, eta_d=eta, kappa=kappa)
            rule = run_rule_sim(sim_df, b)
            no = run_no_battery(sim_df, b)
            saving = (no["adj_cost"] - rule["adj_cost"]) / max(no["adj_cost"], 1e-9)

            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Không pin", fmt_cost(no["adj_cost"]))
            a2.metric("Có pin (rule)", fmt_cost(rule["adj_cost"]))
            a3.metric("Tiết kiệm", fmt_pct(saving), "so với không pin")
            a4.metric("Chu kỳ", f"{rule['cycles']:.1f}")

            sim = sim_df.copy()
            sim["p_rule"] = rule["p"]
            sim["soc_kwh"] = rule["soc"]
            st.markdown("**Công suất**")
            st.line_chart(sim[["load", "pv", "p_rule"]], height=300)
            st.markdown("**Trạng thái sạc (SoC)**")
            st.line_chart(sim[["soc_kwh"]], height=190)
            st.caption(
                "p_rule > 0 là sạc; p_rule < 0 là xả. Rule ưu tiên hấp thụ PV dư, "
                "xả khi giá cao và sạc khi giá thấp."
            )

    st.markdown("---")
    st.caption(
        "Dashboard tổng quan · Dữ liệu và kết quả lấy từ repo · "
        "Không dùng số liệu giả cho phần báo cáo."
    )


main()
