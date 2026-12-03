"""Dashboard Streamlit tổng quan cho dự án Pin + PV + RL.

Chạy local (từ thư mục gốc repo):
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import platform
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timezone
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


@st.cache_data(show_spinner=False)
def load_best_configs() -> dict:
    path = RESULTS / "best_configs.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_bc_metrics() -> dict:
    path = RESULTS / "bc_metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_val_tuning() -> pd.DataFrame:
    path = RESULTS / "val_tuning.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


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
# Chẩn đoán dữ liệu / quản trị
# ---------------------------------------------------------------------------
def data_quality_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Bảng kiểm tra nhanh chất lượng dữ liệu theo giờ."""
    gaps = df.index.to_series().diff().dropna()
    n_dup = int(df.index.duplicated().sum())
    n_missing = int(df.isna().sum().sum())
    n_gap = int((gaps > pd.Timedelta(hours=1)).sum())
    checks = [
        ("Số dòng", f"{len(df):,}", "OK"),
        ("Từ ngày", df.index.min().strftime("%Y-%m-%d %H:%M"), "OK"),
        ("Đến ngày", df.index.max().strftime("%Y-%m-%d %H:%M"), "OK"),
        ("Bước thời gian trung vị", str(gaps.median()) if len(gaps) else "—", "OK"),
        ("Khoảng trống > 1 giờ", f"{n_gap:,}", "OK" if n_gap == 0 else "Cần xem"),
        ("Timestamp trùng", f"{n_dup:,}", "OK" if n_dup == 0 else "Cần xem"),
        ("Ô dữ liệu thiếu", f"{n_missing:,}", "OK" if n_missing == 0 else "Cần xem"),
        ("Load âm", f"{int((df['load'] < 0).sum()):,}", "OK" if (df["load"] < 0).sum() == 0 else "Cần xem"),
        ("PV âm", f"{int((df['pv'] < 0).sum()):,}", "OK" if (df["pv"] < 0).sum() == 0 else "Cần xem"),
        ("Giá <= 0", f"{int((df['price'] <= 0).sum()):,}", "OK" if (df["price"] <= 0).sum() == 0 else "Cần xem"),
        ("Khoảng giá", f"{df['price'].min():,.0f} – {df['price'].max():,.0f} đ/kWh", "OK"),
    ]
    return pd.DataFrame(checks, columns=["Mục kiểm tra", "Giá trị", "Trạng thái"])


def data_columns_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        rows.append(
            {
                "Cột": col,
                "Kiểu": str(df[col].dtype),
                "Thiếu": int(df[col].isna().sum()),
                "Nhỏ nhất": f"{df[col].min():,.3f}" if pd.api.types.is_numeric_dtype(df[col]) else "—",
                "Lớn nhất": f"{df[col].max():,.3f}" if pd.api.types.is_numeric_dtype(df[col]) else "—",
            }
        )
    return pd.DataFrame(rows)


def forecast_metrics_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Sai số dự báo PV/phụ tải trên toàn bộ hoặc một khoảng dữ liệu."""
    rows = []
    for actual, forecast, label in [
        ("pv", "pv_hat", "PV"),
        ("load", "load_hat", "Phụ tải"),
    ]:
        err = df[forecast] - df[actual]
        denom = df[actual].replace(0, np.nan)
        rows.append(
            {
                "Chuỗi": label,
                "MAE": float(err.abs().mean()),
                "RMSE": float(np.sqrt((err**2).mean())),
                "Bias": float(err.mean()),
                "MAPE (%)": float((err.abs() / denom).mean() * 100),
                "Tương quan": float(df[actual].corr(df[forecast])),
            }
        )
    return pd.DataFrame(rows)


def price_band_frame(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["band"] = pd.cut(
        d["price"],
        bins=[-np.inf, 1500, 2700, np.inf],
        labels=["Thấp điểm", "Bình thường", "Cao điểm"],
    )
    agg = (
        d.groupby("band", observed=True)
        .agg(
            hours=("price", "size"),
            price=("price", "mean"),
            load=("load", "mean"),
            pv=("pv", "mean"),
        )
        .reset_index()
    )
    agg["share"] = agg["hours"] / max(int(agg["hours"].sum()), 1)
    return agg


def coverage_frame(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["month"] = d.index.to_period("M").astype(str)
    d["hour_of_day"] = d.index.hour
    return d.groupby(["month", "hour_of_day"]).size().reset_index(name="hours")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_win_rate_frame(
    rl: pd.DataFrame,
    rule_cost: float,
    mpc_cost: float,
) -> pd.DataFrame:
    rows = []
    for algo, label in ALGO_LABELS.items():
        d = rl[rl["algo"] == algo]
        if d.empty:
            continue
        n = len(d)
        rows.append(
            {
                "label": label,
                "n": n,
                "beat_rule": int((d["adj_cost"] < rule_cost).sum()),
                "beat_rule_rate": float((d["adj_cost"] < rule_cost).mean()),
                "beat_mpc": int((d["adj_cost"] < mpc_cost).sum()),
                "beat_mpc_rate": float((d["adj_cost"] < mpc_cost).mean()),
                "best": float(d["adj_cost"].min()),
                "worst": float(d["adj_cost"].max()),
            }
        )
    return pd.DataFrame(rows)


def results_inventory() -> pd.DataFrame:
    rows = []
    for path in sorted(RESULTS.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".csv", ".json", ".txt"}:
            continue
        stat = path.stat()
        size_kb = stat.st_size / 1024
        modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        shape = "—"
        status = "OK"
        if path.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(path)
                shape = f"{len(df):,} × {len(df.columns)}"
            except Exception as exc:  # pragma: no cover - lỗi file hiếm gặp
                shape = "—"
                status = f"Lỗi đọc: {exc.__class__.__name__}"
        elif path.suffix.lower() == ".json":
            shape = "JSON"
        elif path.suffix.lower() == ".txt":
            shape = "TXT"
        rows.append(
            {
                "Tệp": path.name,
                "Kích thước (KB)": size_kb,
                "Số dòng × cột": shape,
                "Cập nhật": modified,
                "Trạng thái": status,
            }
        )
    return pd.DataFrame(rows)


def seed_integrity_frame(rl: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algo, label in ALGO_LABELS.items():
        n_seed = int(rl.loc[rl["algo"] == algo, "seed"].nunique())
        status = "OK" if n_seed == 5 else ("Thiếu seed" if n_seed < 5 else "Dư seed")
        rows.append(
            {
                "Nhóm": "RL",
                "Phương pháp": label,
                "Số seed": str(n_seed),
                "Kỳ vọng": "5",
                "Trạng thái": status,
            }
        )
    for _, r in base.iterrows():
        rows.append(
            {
                "Nhóm": "Baseline",
                "Phương pháp": BASELINE_LABELS.get(r["algo"], r["algo"]),
                "Số seed": "—",
                "Kỳ vọng": "1",
                "Trạng thái": "OK",
            }
        )
    return pd.DataFrame(rows)


def environment_table() -> pd.DataFrame:
    rows = [
        ("Python", platform.python_version()),
        ("Streamlit", st.__version__),
        ("pandas", pd.__version__),
        ("numpy", np.__version__),
        ("Altair", alt.__version__),
        ("Hệ điều hành", platform.platform()),
        ("Thư mục app", str(Path(__file__).resolve().parent)),
        ("Thư mục dữ liệu", str(DATA_PATH.parent)),
        ("Thời điểm kiểm tra", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")),
    ]
    return pd.DataFrame(rows, columns=["Thành phần", "Giá trị"])


def build_results_zip() -> bytes:
    """Đóng gói các file CSV/JSON/TXT trong results/ để tải xuống."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(RESULTS.iterdir()):
            if path.is_file() and path.suffix.lower() in {".csv", ".json", ".txt"}:
                zf.write(path, arcname=str(path.relative_to(ROOT)))
    return buffer.getvalue()


def configured_admin_password() -> str:
    """Đọc mật khẩu admin từ Streamlit secrets hoặc biến môi trường."""
    try:
        password = st.secrets["admin"]["password"]
        if password:
            return str(password)
    except Exception:
        pass
    return os.environ.get("DASHBOARD_ADMIN_PASSWORD", "")


def admin_login_panel() -> bool:
    if st.session_state.get("admin_ok"):
        return True

    password = configured_admin_password()
    if not password:
        st.warning("Tab quản trị chưa được cấu hình mật khẩu.")
        st.markdown(
            """
**Cách bật quản trị**

- **Streamlit Community Cloud:** vào **App settings → Secrets**, thêm:
  ```toml
  [admin]
  password = "mật-khẩu-của-bạn"
  ```
- **Chạy local:** đặt biến môi trường `DASHBOARD_ADMIN_PASSWORD`, hoặc tạo
  `.streamlit/secrets.toml` cùng cấp với thư mục chạy Streamlit.
- Không commit file `secrets.toml` lên GitHub.
"""
        )
        st.caption("Trang quản trị chỉ đọc dữ liệu/kết quả, không sửa nội dung repo.")
        return False

    with st.form("admin_login_form"):
        entered = st.text_input("Mật khẩu quản trị", type="password")
        submitted = st.form_submit_button("Đăng nhập", type="primary")

    if submitted:
        if hmac.compare_digest(entered, password):
            st.session_state.admin_ok = True
            st.session_state.admin_login_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            st.rerun()
        else:
            st.error("Sai mật khẩu.")

    st.caption("Mật khẩu chỉ dùng để mở tab quản trị; không lưu trong mã nguồn.")
    return False


def render_admin(
    hourly: pd.DataFrame,
    base: pd.DataFrame,
    rl: pd.DataFrame,
) -> None:
    top1, top2, top3, top4 = st.columns(4)
    top1.metric("Số giờ dữ liệu", f"{len(hourly):,}")
    top2.metric(
        "Khoảng dữ liệu",
        f"{hourly.index.min():%Y-%m-%d} → {hourly.index.max():%Y-%m-%d}",
    )
    top3.metric("Seed RL", f"{len(rl)}")
    top4.metric("Tệp kết quả", f"{len(results_inventory()):,}")

    st.markdown("### Tệp dữ liệu nguồn")
    data_stat = DATA_PATH.stat()
    st.dataframe(
        pd.DataFrame(
            [
                ("Đường dẫn", str(DATA_PATH)),
                ("Kích thước", f"{data_stat.st_size / 1024 / 1024:.2f} MB"),
                (
                    "Cập nhật",
                    datetime.fromtimestamp(
                        data_stat.st_mtime, tz=timezone.utc
                    ).strftime("%Y-%m-%d %H:%M UTC"),
                ),
                ("SHA-256", file_sha256(DATA_PATH)),
            ],
            columns=["Thuộc tính", "Giá trị"],
        ),
        hide_index=True,
        width="stretch",
    )

    st.markdown("### Kiểm tra schema")
    required_cols = ["load", "pv", "pv_hat", "load_hat", "price", "sell"]
    missing_cols = [c for c in required_cols if c not in hourly.columns]
    schema_rows = [
        ("Cột bắt buộc", ", ".join(required_cols), "OK" if not missing_cols else "Thiếu"),
        ("Cột thiếu", ", ".join(missing_cols) if missing_cols else "—", "OK" if not missing_cols else "Cần xem"),
        ("Index thời gian", str(hourly.index.dtype), "OK" if isinstance(hourly.index, pd.DatetimeIndex) else "Cần xem"),
    ]
    st.dataframe(
        pd.DataFrame(schema_rows, columns=["Mục kiểm tra", "Giá trị", "Trạng thái"]),
        hide_index=True,
        width="stretch",
    )

    st.markdown("### Sức khỏe dữ liệu")
    st.dataframe(data_quality_frame(hourly), hide_index=True, width="stretch")

    st.markdown("### Kiểm tra seed và baseline")
    st.dataframe(seed_integrity_frame(rl, base), hide_index=True, width="stretch")

    st.markdown("### Kho tệp kết quả")
    inventory = results_inventory()
    st.dataframe(inventory, hide_index=True, width="stretch")
    monitors = list((RESULTS / "monitors").glob("*.csv"))
    model_files = list((RESULTS / "models").glob("*")) if (RESULTS / "models").exists() else []
    st.caption(
        f"Monitor files: {len(monitors)} · Model files: {len(model_files)} · "
        "Model files không bắt buộc cho dashboard."
    )

    st.markdown("### Tải xuống")
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            "Dữ liệu theo giờ (CSV)",
            data=DATA_PATH.read_bytes(),
            file_name="hourly.csv",
            mime="text/csv",
        )
    with dl2:
        summary_tables = RESULTS / "summary_tables.txt"
        st.download_button(
            "Bảng tổng hợp (TXT)",
            data=summary_tables.read_bytes() if summary_tables.exists() else b"",
            file_name="summary_tables.txt",
            mime="text/plain",
            disabled=not summary_tables.exists(),
        )
    with dl3:
        st.download_button(
            "Gói kết quả (ZIP)",
            data=build_results_zip(),
            file_name="pv_battery_results.zip",
            mime="application/zip",
        )

    st.markdown("### Môi trường chạy")
    st.dataframe(environment_table(), hide_index=True, width="stretch")

    st.markdown("### Bảo trì")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Xoá cache và tải lại", width="stretch"):
            st.cache_data.clear()
            st.rerun()
    with b2:
        if st.button("Đăng xuất quản trị", width="stretch"):
            st.session_state.pop("admin_ok", None)
            st.session_state.pop("admin_login_at", None)
            st.rerun()

    login_at = st.session_state.get("admin_login_at")
    if login_at:
        st.caption(f"Phiên quản trị bắt đầu: {login_at}")

    st.info(
        "Trang quản trị là lớp kiểm tra vận hành, không phải hệ thống phân quyền đầy đủ. "
        "Với dữ liệu nhạy cảm, nên dùng SSO/reverse proxy và không công khai app."
    )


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
    st.warning(
        "**Giả định dự báo PV:** trong mô phỏng, `pv_hat` là **oracle forecast có nhiễu** "
        "(tính từ thời tiết thực tương lai + nhiễu log-normal), không phải dự báo nhân quả. "
        "Kết quả là **upper bound** theo chất lượng dự báo, không dùng để khẳng định hiệu quả "
        "triển khai thực tế. `load_hat` là persistence từ quá khứ nên nhân quả. "
        "Xem thêm tab **Mô hình & siêu tham số → Giới hạn**."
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
    no_row = base.loc[base["algo"] == "no_battery"].iloc[0]
    lp_row = base.loc[base["algo"] == "lp_oracle"].iloc[0]
    rl_summary = summary[summary["type"] == "RL"].sort_values("adj_cost")
    if rl_summary.empty:
        st.error("Chưa có kết quả RL trong `results/`.")
        st.stop()
    best_rl = rl_summary.iloc[0]
    best_label = str(best_rl["label"])
    gap_pct = (best_rl["adj_cost"] - rule_row["adj_cost"]) / rule_row["adj_cost"] * 100

    st.sidebar.title("🔋 PV + Battery RL")
    st.sidebar.markdown(
        "Dashboard đọc trực tiếp kết quả đã huấn luyện trong `results/` và dữ liệu "
        "theo giờ trong `data/processed/`."
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "**Nguồn dữ liệu**\n\n"
        "- CU-BEMS (phụ tải 2018–2019, Bangkok — proxy)\n"
        "- Open-Meteo (bức xạ, nhiệt độ)\n"
        "- Biểu giá lịch sử QĐ 4495 / QĐ 648\n"
        "- Biểu giá 2026 QĐ 2892 / QĐ 963 (zero-shot)"
    )
    st.sidebar.caption("Dữ liệu báo cáo: 2018-07-01 → 2019-12-31.")
    st.sidebar.caption(
        "CU-BEMS là proxy để kiểm tra transferability, không phải case study đo đạc tại Việt Nam."
    )
    st.sidebar.markdown("---")
    if st.session_state.get("admin_ok"):
        st.sidebar.success("Quản trị đã đăng nhập")
    else:
        st.sidebar.caption("Quản trị: mở tab **Quản trị** để đăng nhập.")

    tabs = st.tabs(
        [
            "Tổng quan",
            "Dữ liệu & biểu giá",
            "So sánh phương pháp",
            "Học & độ bền",
            "Mô phỏng nhanh",
            "Phân tích chuyên sâu",
            "Mô hình & siêu tham số",
            "Quản trị",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Tổng quan
    # ------------------------------------------------------------------
    with tabs[0]:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            f"{best_label} (tốt nhất RL)",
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
            "Best RL vs rule",
            f"{gap_pct:+.2f}%",
            "chi phí cao hơn rule",
            delta_color="inverse",
        )

        st.markdown("### Chỉ số bổ sung")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric(
            "LP Oracle (cận dưới)",
            fmt_cost(lp_row["adj_cost"]),
            "chi phí nhỏ nhất",
            delta_color="off",
        )
        d2.metric(
            "Không pin (mốc)",
            fmt_cost(no_row["adj_cost"]),
            "chưa tối ưu",
            delta_color="off",
        )
        d3.metric(
            "Best RL vs không pin",
            fmt_pct((no_row["adj_cost"] - best_rl["adj_cost"]) / no_row["adj_cost"]),
            "tiết kiệm chi phí",
        )
        d4.metric(
            "Quy mô thực nghiệm",
            f"{len(rl)} seed-runs",
            f"{rl['algo'].nunique()} tác tử RL",
            delta_color="off",
        )

        st.markdown("### Kết luận nhanh")
        st.markdown(
            f"""
- **{best_label}** là tác tử RL tốt nhất: `adj_cost ≈ {fmt_cost(best_rl['adj_cost'])}`,
  tiết kiệm **{fmt_pct(best_rl['saving'])}** so với LP oracle.
- Tác tử này **vượt MPC dự báo** và chỉ còn cách rule khoảng
  **{gap_pct:.2f}%** — tức là gần như bắt kịp rule.
- **RL thuần** (PPO/SAC/custom PPO) chưa ổn định bằng residual/BC; các seed yếu
  thường rơi vào nghiệm biên SoC.
- Điểm mạnh của residual/BC đến từ **rule prior**, không phải khả năng khai thác
  dự báo tốt hơn rule.
"""
        )

        st.markdown("### Bảng xếp hạng nhanh")
        quick = summary.sort_values("adj_cost").head(6).copy()
        quick["Chi phí"] = quick["adj_cost"].map(fmt_cost)
        quick["Tiết kiệm/LP"] = quick["saving"].map(fmt_pct)
        quick["Chu kỳ"] = quick["cycles"].map(lambda x: f"{x:.1f}")
        st.dataframe(
            quick[["label", "type", "Chi phí", "Tiết kiệm/LP", "Chu kỳ"]].rename(
                columns={"label": "Phương pháp", "type": "Loại"}
            ),
            hide_index=True,
            width="stretch",
        )

        st.markdown("### Độ phủ dữ liệu")
        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Số giờ", f"{len(hourly):,}")
        v2.metric("Bắt đầu", hourly.index.min().strftime("%Y-%m-%d"))
        v3.metric("Kết thúc", hourly.index.max().strftime("%Y-%m-%d"))
        v4.metric("Ô dữ liệu thiếu", f"{int(hourly.isna().sum().sum()):,}")

        with st.expander("Cách đọc các chỉ số"):
            st.markdown(
                """
- **adj_cost** là chi phí điện đã hiệu chỉnh theo giá trị năng lượng còn lại trong pin
  cuối kỳ; đây là chỉ số dùng xuyên suốt dashboard.
- **Tiết kiệm/LP** chuẩn hoá theo khoảng cách giữa “không pin” và LP Oracle:
  `(no_battery − method) / (no_battery − LP)`. Giá trị càng cao càng tốt.
- **Chu kỳ** là số chu kỳ sạc–xả tương đương; quá cao có thể làm tăng hao mòn.
- **RL** gồm PPO/SAC/custom PPO/residual/BC; **Baseline** là rule/MPC; **Oracle**
  là LP biết trước toàn bộ chuỗi giá và phụ tải.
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
            "Dữ liệu đã qua xử lý: phụ tải CU-BEMS (Bangkok — proxy), PV từ Open-Meteo, "
            "dự báo load/PV và biểu giá EVN theo ngày. `--synthetic` không được dùng cho kết quả báo cáo."
        )

        st.markdown("### Biểu giá 2026 (zero-shot)")
        st.caption(
            "QĐ 2892/QĐ-BCT hiệu lực 01/11/2026, kinh doanh khác cấp trung áp trở lên, chưa VAT; "
            "khung giờ theo QĐ 963/QĐ-BCT hiệu lực 22/04/2026."
        )
        tariff_2026 = pd.DataFrame(
            [
                ("Bình thường", "2.829", "Các giờ còn lại"),
                ("Thấp điểm", "1.577", "00:00–06:00"),
                ("Cao điểm", "4.924", "17:30–22:30, Thứ 2–Thứ 7; Chủ nhật không cao điểm"),
            ],
            columns=["Nhóm giá", "Giá (đ/kWh)", "Khung giờ"],
        )
        st.dataframe(tariff_2026, hide_index=True, width="stretch")
        st.caption(
            "Đây là kịch bản đánh giá zero-shot, không dùng để huấn luyện lại policy. "
            "Chi phí tuyệt đối tăng khoảng 26,8% so với biểu giá lịch sử."
        )

        st.markdown("### Chất lượng dữ liệu toàn bộ")
        with st.expander("Kiểm tra chi tiết", expanded=False):
            st.dataframe(data_quality_frame(hourly), hide_index=True, width="stretch")
            st.markdown("**Mô tả cột**")
            st.dataframe(data_columns_frame(hourly), hide_index=True, width="stretch")
        gap_series = hourly.index.to_series().diff()
        gaps = gap_series[gap_series > pd.Timedelta(hours=1)]
        if not gaps.empty:
            st.warning(
                f"Có {len(gaps)} khoảng trống >1 giờ; khoảng lớn nhất kéo dài "
                f"{gaps.max().total_seconds() / 3600:.0f} giờ (tương đương "
                f"{gaps.max().total_seconds() / 3600 - 1:.0f} giờ thiếu dữ liệu). "
                "Test 2019 liên tục, nhưng train có lỗ hổng nên episode lấy mẫu "
                "ngẫu nhiên có thể bắc qua gap."
            )

        st.markdown("### Diễn biến theo tháng")
        monthly = hourly.resample("MS").agg(
            {"load": "mean", "pv": "mean", "price": "mean"}
        )
        st.line_chart(monthly[["load", "pv"]], height=260)
        st.line_chart(monthly[["price"]], height=180)
        st.caption(
            "Giá trị là trung bình theo giờ trong từng tháng; tháng đầu/cuối có thể "
            "chưa đủ ngày do phạm vi dữ liệu."
        )

        if not view.empty:
            st.markdown("### Phân bố giá trong khoảng đã chọn")
            hist = (
                alt.Chart(view.reset_index())
                .mark_bar(color="#f59e0b", opacity=0.8)
                .encode(
                    x=alt.X("price:Q", bin=alt.Bin(maxbins=30), title="Giá (đ/kWh)"),
                    y=alt.Y("count()", title="Số giờ"),
                    tooltip=[alt.Tooltip("count():Q", title="Số giờ")],
                )
                .properties(height=230)
            )
            st.altair_chart(hist, width="stretch")

            st.download_button(
                "Tải dữ liệu khoảng đã chọn (CSV)",
                data=view.reset_index().to_csv(index=False).encode("utf-8-sig"),
                file_name=f"hourly_{start}_{end}.csv",
                mime="text/csv",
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

        st.markdown("### Thống kê theo seed")
        seed_stats = (
            rl.groupby("algo")
            .agg(
                n=("seed", "nunique"),
                mean=("adj_cost", "mean"),
                std=("adj_cost", "std"),
                min=("adj_cost", "min"),
                max=("adj_cost", "max"),
                saving=("saving_ratio_vs_LP", "mean"),
            )
            .reset_index()
        )
        seed_stats["label"] = seed_stats["algo"].map(ALGO_LABELS)
        seed_stats["gap_vs_rule"] = (
            (seed_stats["mean"] - rule_row["adj_cost"]) / rule_row["adj_cost"] * 100
        )
        seed_display = seed_stats.sort_values("mean").copy()
        seed_display["mean"] = seed_display["mean"].map(fmt_cost)
        seed_display["std"] = seed_display["std"].map(
            lambda x: f"{x / 1e8:.3f} × 10⁸" if pd.notna(x) else "—"
        )
        seed_display["min"] = seed_display["min"].map(fmt_cost)
        seed_display["max"] = seed_display["max"].map(fmt_cost)
        seed_display["saving"] = seed_display["saving"].map(fmt_pct)
        seed_display["gap_vs_rule"] = seed_display["gap_vs_rule"].map(
            lambda x: f"{x:+.2f}%"
        )
        st.dataframe(
            seed_display[
                ["label", "n", "mean", "std", "min", "max", "saving", "gap_vs_rule"]
            ].rename(
                columns={
                    "label": "Tác tử",
                    "n": "Số seed",
                    "mean": "adj_cost TB",
                    "std": "Độ lệch chuẩn",
                    "min": "Tốt nhất",
                    "max": "Xấu nhất",
                    "saving": "Tiết kiệm/LP",
                    "gap_vs_rule": "So với rule",
                }
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Độ lệch chuẩn lớn cho thấy kết quả phụ thuộc seed; đây là lý do cần "
            "báo cáo cả phân bố thay vì chỉ seed tốt nhất."
        )

        st.markdown("### Đối đầu trực tiếp theo seed")
        win_rate = seed_win_rate_frame(
            rl,
            float(rule_row["adj_cost"]),
            float(mpc_row["adj_cost"]),
        )
        if not win_rate.empty:
            win_show = win_rate.copy()
            win_show["beat_rule_rate"] = win_show["beat_rule_rate"].map(fmt_pct)
            win_show["beat_mpc_rate"] = win_show["beat_mpc_rate"].map(fmt_pct)
            win_show["best"] = win_show["best"].map(fmt_cost)
            win_show["worst"] = win_show["worst"].map(fmt_cost)
            st.dataframe(
                win_show.rename(
                    columns={
                        "label": "Tác tử",
                        "n": "Số seed",
                        "beat_rule": "Seed thắng rule",
                        "beat_rule_rate": "Tỷ lệ thắng rule",
                        "beat_mpc": "Seed thắng MPC",
                        "beat_mpc_rate": "Tỷ lệ thắng MPC",
                        "best": "Tốt nhất",
                        "worst": "Xấu nhất",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "“Thắng” nghĩa là `adj_cost` của seed thấp hơn baseline tương ứng. "
                "Đây là thống kê trên 5 seed, không phải xác suất triển khai."
            )

        st.markdown("**Phân tán theo seed**")
        st.altair_chart(
            seed_scatter_chart(rl, float(rule_row["adj_cost"])),
            width="stretch",
        )
        st.caption("Đường đỏ đứt nét là mức chi phí của rule; thấp hơn là tốt hơn.")

        st.markdown("**Phân bố chi phí theo seed**")
        box_df = rl[["algo", "seed", "adj_cost"]].copy()
        box_df["label"] = box_df["algo"].map(ALGO_LABELS)
        box_order = [ALGO_LABELS[a] for a in RL_FILES if a in set(box_df["algo"])]
        box_base = (
            alt.Chart(box_df)
            .mark_boxplot(extent="min-max", size=48)
            .encode(
                x=alt.X("label:N", sort=box_order, title=None),
                y=alt.Y("adj_cost:Q", title="Chi phí hiệu chỉnh (đ)"),
                color=alt.Color("label:N", legend=None),
                tooltip=[
                    alt.Tooltip("label:N", title="Tác tử"),
                    alt.Tooltip("adj_cost:Q", title="adj_cost", format=".3e"),
                ],
            )
        )
        rule_line = (
            alt.Chart(pd.DataFrame({"y": [float(rule_row["adj_cost"])]}))
            .mark_rule(color="#dc2626", strokeDash=[5, 5])
            .encode(y="y:Q")
        )
        st.altair_chart((box_base + rule_line).properties(height=320), width="stretch")
        st.caption("Hộp cho thấy trung vị và khoảng phân bố; đường đỏ là rule.")

        with st.expander("Bảng 25 seed đầy đủ"):
            seed_full = rl[
                [
                    "algo",
                    "seed",
                    "adj_cost",
                    "cost",
                    "saving_ratio_vs_LP",
                    "self_consumption",
                    "cycles",
                ]
            ].copy()
            seed_full["algo"] = seed_full["algo"].map(ALGO_LABELS)
            seed_full["adj_cost"] = seed_full["adj_cost"].map(fmt_cost)
            seed_full["cost"] = seed_full["cost"].map(fmt_cost)
            seed_full["saving_ratio_vs_LP"] = seed_full[
                "saving_ratio_vs_LP"
            ].map(fmt_pct)
            seed_full["self_consumption"] = seed_full["self_consumption"].map(fmt_pct)
            seed_full["cycles"] = seed_full["cycles"].map(lambda x: f"{x:.1f}")
            st.dataframe(
                seed_full.rename(
                    columns={
                        "algo": "Tác tử",
                        "seed": "Seed",
                        "adj_cost": "adj_cost",
                        "cost": "cost",
                        "saving_ratio_vs_LP": "Tiết kiệm/LP",
                        "self_consumption": "Tự tiêu thụ",
                        "cycles": "Chu kỳ",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.download_button(
                "Tải bảng seed (CSV)",
                data=rl.to_csv(index=False).encode("utf-8-sig"),
                file_name="rl_seed_metrics.csv",
                mime="text/csv",
            )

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

        comp_stats = (
            d[["energy_cost", "deg_cost", "terminal_adj"]]
            .agg(["mean", "min", "max"])
            .T.reset_index()
        )
        comp_stats.columns = ["Thành phần", "Trung bình", "Nhỏ nhất", "Lớn nhất"]
        comp_stats["Thành phần"] = [
            "Chi phí năng lượng",
            "Hao mòn pin",
            "Điều chỉnh SoC cuối",
        ]
        for col in ["Trung bình", "Nhỏ nhất", "Lớn nhất"]:
            comp_stats[col] = comp_stats[col].map(lambda x: f"{x:,.0f} đ")
        st.dataframe(comp_stats, hide_index=True, width="stretch")
        st.caption("Giá trị âm của điều chỉnh SoC cuối nghĩa là pin còn dư năng lượng cuối kỳ.")

    # ------------------------------------------------------------------
    # Tab 4: Học & độ bền
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Đường cong học")
        if LEARNING_CURVE.exists():
            st.image(str(LEARNING_CURVE), width="stretch")
            st.caption(
                "Hai ô: RL thuần (PPO tự cài/PPO/SAC) và biến thể bám rule/prior (PPO+BC/PPO residual). "
                "Bốn đường ngang là reward trung bình mỗi episode 168 giờ của baseline tất định, "
                "chạy qua chính môi trường huấn luyện (SoC đầu 150 kWh, cùng v_term/r_scale/shaping) "
                "trên các cửa sổ tuần của tập train; đường học có nhiễu hành động nên thấp hơn nhẹ."
            )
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

        st.markdown("### Bảng độ bền")
        if kind == "pv":
            d_rob = rob[rob["scenario"].str.startswith("sigma=")].copy()
        elif kind == "load":
            d_rob = rob[rob["scenario"].str.startswith("load_sigma=")].copy()
        else:
            d_rob = rob[rob["scenario"] == "tariff_2026_zero_shot"].copy()

        if not d_rob.empty:
            rule_by_scenario = (
                rob.loc[rob["algo"] == "rule"]
                .set_index("scenario")["mean"]
                .to_dict()
            )
            d_rob["rule_cost"] = d_rob["scenario"].map(rule_by_scenario)
            d_rob["gap_vs_rule"] = (
                (d_rob["mean"] - d_rob["rule_cost"]) / d_rob["rule_cost"] * 100
            )
            if kind == "tariff":
                rob_table = d_rob[
                    [
                        "algo",
                        "n_seeds",
                        "mean",
                        "saving_mean",
                        "saving_ci_low",
                        "saving_ci_high",
                        "gap_vs_rule",
                    ]
                ].copy()
            else:
                rob_table = (
                    d_rob.groupby("algo")
                    .agg(
                        n_seeds=("n_seeds", "max"),
                        scenarios=("scenario", "nunique"),
                        mean=("mean", "mean"),
                        saving_mean=("saving_mean", "mean"),
                        saving_worst=("saving_mean", "min"),
                        saving_best=("saving_mean", "max"),
                        gap_vs_rule=("gap_vs_rule", "mean"),
                    )
                    .reset_index()
                )
            rob_table["label"] = rob_table["algo"].map(ALGO_LABELS)
            if "scenarios" in rob_table.columns:
                rob_table["scenarios"] = rob_table["scenarios"].astype(int)
            for col in ["mean"]:
                rob_table[col] = rob_table[col].map(fmt_cost)
            for col in ["saving_mean", "saving_ci_low", "saving_ci_high", "saving_worst", "saving_best"]:
                if col in rob_table.columns:
                    rob_table[col] = rob_table[col].map(fmt_pct)
            rob_table["gap_vs_rule"] = rob_table["gap_vs_rule"].map(
                lambda x: f"{x:+.2f}%" if pd.notna(x) else "—"
            )
            cols = ["label", "n_seeds"]
            if "scenarios" in rob_table.columns:
                cols.append("scenarios")
            cols += ["mean", "saving_mean", "gap_vs_rule"]
            cols += [c for c in ["saving_worst", "saving_best", "saving_ci_low", "saving_ci_high"] if c in rob_table.columns]
            st.dataframe(
                rob_table[cols].rename(
                    columns={
                        "label": "Tác tử",
                        "n_seeds": "Seed",
                        "scenarios": "Số kịch bản",
                        "mean": "adj_cost TB",
                        "saving_mean": "Tiết kiệm TB",
                        "saving_worst": "Tiết kiệm xấu nhất",
                        "saving_best": "Tiết kiệm tốt nhất",
                        "saving_ci_low": "CI thấp",
                        "saving_ci_high": "CI cao",
                        "gap_vs_rule": "So với rule",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Với nhiễu PV/phụ tải, bảng tổng hợp trên nhiều mức sigma; "
                "với tariff 2026, bảng là kết quả zero-shot."
            )

        st.markdown("### Bản đồ độ bền")
        rob_heat = rob.copy()
        rob_heat["label"] = rob_heat["algo"].map(ALGO_LABELS)
        rob_heat = rob_heat[rob_heat["label"].notna()].copy()
        heat_chart = (
            alt.Chart(rob_heat)
            .mark_rect()
            .encode(
                x=alt.X("scenario:N", title=None),
                y=alt.Y("label:N", title=None),
                color=alt.Color(
                    "saving_mean:Q",
                    scale=alt.Scale(scheme="redyellowgreen", domain=[-0.5, 1.0]),
                    title="Tiết kiệm TB",
                ),
                tooltip=[
                    alt.Tooltip("label:N", title="Tác tử"),
                    alt.Tooltip("scenario:N", title="Kịch bản"),
                    alt.Tooltip("n_seeds:Q", title="Seed"),
                    alt.Tooltip("saving_mean:Q", title="Tiết kiệm TB", format=".1%"),
                    alt.Tooltip("saving_ci_low:Q", title="CI thấp", format=".1%"),
                    alt.Tooltip("saving_ci_high:Q", title="CI cao", format=".1%"),
                ],
            )
            .properties(height=max(280, 32 * rob_heat["label"].nunique()))
        )
        st.altair_chart(heat_chart, width="stretch")
        st.caption(
            "Màu xanh là tiết kiệm cao, đỏ là thấp/âm. Các cột là toàn bộ kịch bản "
            "nhiễu PV, nhiễu phụ tải và tariff 2026."
        )
        with st.expander("Bảng tất cả kịch bản độ bền"):
            rob_all = rob.copy()
            rob_all["algo"] = rob_all["algo"].map(
                lambda x: ALGO_LABELS.get(x, BASELINE_LABELS.get(x, x))
            )
            show_cols = [
                "scenario",
                "algo",
                "n_seeds",
                "mean",
                "std",
                "saving_mean",
                "saving_ci_low",
                "saving_ci_high",
            ]
            rob_all = rob_all[show_cols].copy()
            rob_all["mean"] = rob_all["mean"].map(fmt_cost)
            rob_all["std"] = rob_all["std"].map(lambda x: f"{x:,.0f}")
            for col in ["saving_mean", "saving_ci_low", "saving_ci_high"]:
                rob_all[col] = rob_all[col].map(fmt_pct)
            st.dataframe(
                rob_all.rename(
                    columns={
                        "scenario": "Kịch bản",
                        "algo": "Phương pháp",
                        "n_seeds": "Seed",
                        "mean": "adj_cost TB",
                        "std": "Độ lệch chuẩn",
                        "saving_mean": "Tiết kiệm TB",
                        "saving_ci_low": "CI thấp",
                        "saving_ci_high": "CI cao",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            st.download_button(
                "Tải bảng độ bền (CSV)",
                data=rob.to_csv(index=False).encode("utf-8-sig"),
                file_name="robustness_summary.csv",
                mime="text/csv",
            )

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

            st.markdown("**Mức thay đổi hành động**")
            action_agg = (
                d.groupby("perturbation", as_index=False)
                .agg(
                    action=("mean_abs_action_change", "mean"),
                    frac=("action_change_frac", "mean"),
                )
            )
            action_agg["label"] = action_agg["perturbation"].map(PERTURB_LABELS)
            action_chart = (
                alt.Chart(action_agg)
                .mark_bar(color="#0f766e")
                .encode(
                    x=alt.X("action:Q", title="|Δp| trung bình"),
                    y=alt.Y("label:N", sort="-x", title=None),
                    tooltip=[
                        alt.Tooltip("label:N", title="Nhiễu"),
                        alt.Tooltip("action:Q", title="|Δp| TB", format=".3f"),
                        alt.Tooltip("frac:Q", title="Tỷ lệ thay đổi", format=".1%"),
                    ],
                )
                .properties(height=260)
            )
            st.altair_chart(action_chart, width="stretch")

            with st.expander("Bảng importance đầy đủ"):
                imp_show = d[
                    [
                        "seed",
                        "perturbation",
                        "adj_cost",
                        "delta_cost",
                        "delta_cost_pct",
                        "mean_abs_action_change",
                        "action_change_frac",
                    ]
                ].copy()
                imp_show["perturbation"] = imp_show["perturbation"].map(
                    lambda x: PERTURB_LABELS.get(x, x)
                )
                imp_show["adj_cost"] = imp_show["adj_cost"].map(fmt_cost)
                imp_show["delta_cost"] = imp_show["delta_cost"].map(
                    lambda x: f"{x:+,.0f} đ"
                )
                imp_show["delta_cost_pct"] = imp_show["delta_cost_pct"].map(
                    lambda x: f"{x:+.2f}%"
                )
                imp_show["mean_abs_action_change"] = imp_show[
                    "mean_abs_action_change"
                ].map(lambda x: f"{x:.3f}")
                imp_show["action_change_frac"] = imp_show[
                    "action_change_frac"
                ].map(fmt_pct)
                st.dataframe(imp_show, hide_index=True, width="stretch")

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
            net = sim["load"] - sim["pv"]
            net_after = net + sim["p_rule"]
            sim["grid_import"] = np.maximum(net_after, 0.0)
            sim["grid_export"] = np.maximum(-net_after, 0.0)
            sim["grid_import_no"] = np.maximum(net, 0.0)
            sim["grid_export_no"] = np.maximum(-net, 0.0)
            sim["cost_rule"] = (
                sim["price"] * sim["grid_import"]
                - sim["sell"] * sim["grid_export"]
                + b.kappa * sim["p_rule"].abs()
            ) * b.dt
            sim["cost_no"] = (
                sim["price"] * sim["grid_import_no"]
                - sim["sell"] * sim["grid_export_no"]
            ) * b.dt

            charge_kwh = float(sim.loc[sim["p_rule"] > 0, "p_rule"].sum() * b.dt)
            discharge_kwh = float(-sim.loc[sim["p_rule"] < 0, "p_rule"].sum() * b.dt)
            import_kwh = float(sim["grid_import"].sum() * b.dt)
            export_kwh = float(sim["grid_export"].sum() * b.dt)
            final_soc = float(sim["soc_kwh"].iloc[-1])
            avg_daily_cost = float(rule["cost"] / max(len(sim) / 24, 1))
            deg_cost = b.kappa * float(sim["p_rule"].abs().sum() * b.dt)

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Nạp pin", f"{charge_kwh:,.0f} kWh")
            b2.metric("Xả pin", f"{discharge_kwh:,.0f} kWh")
            b3.metric("Mua từ lưới", f"{import_kwh:,.0f} kWh")
            b4.metric("Bán lên lưới", f"{export_kwh:,.0f} kWh")

            c1, c2, c3 = st.columns(3)
            c1.metric("SoC cuối", f"{final_soc:,.0f} kWh")
            c2.metric("Chi phí TB/ngày", fmt_cost(avg_daily_cost))
            c3.metric("Hao mòn pin", fmt_cost(deg_cost))
            st.caption(
                "SoC cuối khác 50% sẽ được phản ánh trong adj_cost qua giá trị năng lượng cuối kỳ."
            )

            st.markdown("**Công suất**")
            st.line_chart(sim[["load", "pv", "p_rule"]], height=300)
            st.markdown("**Trạng thái sạc (SoC)**")
            st.line_chart(sim[["soc_kwh"]], height=190)
            st.markdown("**Trao đổi với lưới**")
            st.line_chart(sim[["grid_import", "grid_export"]], height=220)
            st.caption(
                "p_rule > 0 là sạc; p_rule < 0 là xả. Rule ưu tiên hấp thụ PV dư, "
                "xả khi giá cao và sạc khi giá thấp."
            )

            sim["date"] = pd.to_datetime(sim.index).date
            daily = (
                sim.groupby("date", as_index=False)
                .agg(
                    load=("load", "sum"),
                    pv=("pv", "sum"),
                    cost_no=("cost_no", "sum"),
                    cost_rule=("cost_rule", "sum"),
                    soc_end=("soc_kwh", "last"),
                )
            )
            daily["date"] = pd.to_datetime(daily["date"])
            daily_long = daily.melt(
                id_vars="date",
                value_vars=["cost_no", "cost_rule"],
                var_name="method",
                value_name="cost",
            )
            daily_long["method"] = daily_long["method"].map(
                {"cost_no": "Không pin", "cost_rule": "Có pin (rule)"}
            )
            daily_chart = (
                alt.Chart(daily_long)
                .mark_line(point=True)
                .encode(
                    x=alt.X("date:T", title="Ngày"),
                    y=alt.Y("cost:Q", title="Chi phí (đ)"),
                    color=alt.Color("method:N", title=None),
                    tooltip=[
                        alt.Tooltip("date:T", title="Ngày", format="%Y-%m-%d"),
                        alt.Tooltip("method:N", title="Phương án"),
                        alt.Tooltip("cost:Q", title="Chi phí", format=",.0f"),
                    ],
                )
                .properties(height=300)
            )
            st.markdown("**Chi phí theo ngày**")
            st.altair_chart(daily_chart, width="stretch")

            with st.expander("Bảng chi tiết theo ngày"):
                daily_show = daily.copy()
                daily_show["date"] = daily_show["date"].dt.strftime("%Y-%m-%d")
                daily_show["cost_no"] = daily_show["cost_no"].map(fmt_cost)
                daily_show["cost_rule"] = daily_show["cost_rule"].map(fmt_cost)
                daily_show["soc_end"] = daily_show["soc_end"].map(lambda x: f"{x:.0f} kWh")
                st.dataframe(
                    daily_show.rename(
                        columns={
                            "date": "Ngày",
                            "load": "Phụ tải (kWh)",
                            "pv": "PV (kWh)",
                            "cost_no": "Chi phí không pin",
                            "cost_rule": "Chi phí có pin",
                            "soc_end": "SoC cuối ngày",
                        }
                    ),
                    hide_index=True,
                    width="stretch",
                )

            st.download_button(
                "Tải kết quả mô phỏng (CSV)",
                data=sim.reset_index().to_csv(index=False).encode("utf-8-sig"),
                file_name=f"simulation_{s0}_{s1}.csv",
                mime="text/csv",
            )

            with st.expander("Giả thiết và công thức mô phỏng"):
                st.markdown(
                    f"""
- Pin có dung lượng `E = {b.E:.0f} kWh`, công suất `P = {b.P:.0f} kW`,
  hiệu suất `ηc = ηd = {b.eta_c:.2f}`, hao mòn `κ = {b.kappa:.0f} đ/kWh`.
- Giới hạn SoC: `{b.smin:.0f}–{b.smax:.0f} kWh`; SoC đầu kỳ: `{b.s0:.0f} kWh`.
- Công suất dương là sạc, âm là xả; công suất được cắt theo `P` và giới hạn SoC.
- Chi phí mỗi giờ:
  `price × mua_lưới − sell × bán_lưới + κ × |p|`.
- `adj_cost` trừ đi giá trị năng lượng còn lại cuối kỳ theo giá trung bình.
- Đây là mô phỏng **rule-based**, không phải chính sách RL đã huấn luyện.
"""
                )

    # ------------------------------------------------------------------
    # Tab 6: Phân tích chuyên sâu
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader("Phân tích chuyên sâu dữ liệu và dự báo")
        st.caption(
            "Các chỉ số dưới đây giúp kiểm tra chất lượng tín hiệu đầu vào, "
            "cơ cấu biểu giá và mức độ phủ của dữ liệu theo thời gian."
        )

        min_d, max_d = hourly.index.min().date(), hourly.index.max().date()
        deep_default_start = max(min_d, date(2018, 7, 1))
        deep_default_end = min(max_d, date(2018, 7, 31))
        deep_picked = st.date_input(
            "Khoảng phân tích",
            value=(deep_default_start, deep_default_end),
            min_value=min_d,
            max_value=max_d,
            key="deep_dates",
        )
        d_start, d_end = date_bounds(
            deep_picked, deep_default_start, deep_default_end
        )
        deep = hourly.loc[str(d_start) : f"{d_end} 23:59:59"]

        if deep.empty:
            st.warning("Khoảng đã chọn không có dữ liệu.")
        else:
            st.markdown("### Chất lượng dự báo")
            fm = forecast_metrics_frame(deep)
            fm_show = fm.copy()
            for col in ["MAE", "RMSE", "Bias"]:
                fm_show[col] = fm_show[col].map(lambda x: f"{x:,.2f}")
            fm_show["MAPE (%)"] = fm_show["MAPE (%)"].map(lambda x: f"{x:.2f}%")
            fm_show["Tương quan"] = fm_show["Tương quan"].map(lambda x: f"{x:.3f}")
            st.dataframe(fm_show, hide_index=True, width="stretch")
            st.caption(
                "MAE/RMSE càng nhỏ càng tốt; Bias dương nghĩa là dự báo cao hơn thực tế. "
                "MAPE được tính trên các giờ có giá trị thực dương."
            )

            sample = (
                deep.sample(min(len(deep), 2000), random_state=0)
                .reset_index()
                .copy()
            )
            pv_max = float(max(deep["pv"].max(), deep["pv_hat"].max(), 1.0))
            load_max = float(max(deep["load"].max(), deep["load_hat"].max(), 1.0))
            sc1, sc2 = st.columns(2)
            with sc1:
                pv_scatter = (
                    alt.Chart(sample)
                    .mark_circle(size=18, opacity=0.35, color="#0f766e")
                    .encode(
                        x=alt.X("pv:Q", title="PV thực (kW)"),
                        y=alt.Y("pv_hat:Q", title="PV dự báo (kW)"),
                        tooltip=[
                            alt.Tooltip("hour:T", title="Thời điểm", format="%Y-%m-%d %H:%M"),
                            alt.Tooltip("pv:Q", title="PV thực", format=".2f"),
                            alt.Tooltip("pv_hat:Q", title="PV dự báo", format=".2f"),
                        ],
                    )
                )
                pv_ref = (
                    alt.Chart(pd.DataFrame({"x": [0, pv_max], "y": [0, pv_max]}))
                    .mark_line(color="#dc2626", strokeDash=[4, 4])
                    .encode(x="x:Q", y="y:Q")
                )
                st.altair_chart(
                    (pv_scatter + pv_ref).properties(height=280, title="PV: thực tế vs dự báo"),
                    width="stretch",
                )
            with sc2:
                load_scatter = (
                    alt.Chart(sample)
                    .mark_circle(size=18, opacity=0.35, color="#2563eb")
                    .encode(
                        x=alt.X("load:Q", title="Phụ tải thực (kW)"),
                        y=alt.Y("load_hat:Q", title="Phụ tải dự báo (kW)"),
                        tooltip=[
                            alt.Tooltip("hour:T", title="Thời điểm", format="%Y-%m-%d %H:%M"),
                            alt.Tooltip("load:Q", title="Phụ tải thực", format=".2f"),
                            alt.Tooltip("load_hat:Q", title="Phụ tải dự báo", format=".2f"),
                        ],
                    )
                )
                load_ref = (
                    alt.Chart(pd.DataFrame({"x": [0, load_max], "y": [0, load_max]}))
                    .mark_line(color="#dc2626", strokeDash=[4, 4])
                    .encode(x="x:Q", y="y:Q")
                )
                st.altair_chart(
                    (load_scatter + load_ref).properties(
                        height=280, title="Phụ tải: thực tế vs dự báo"
                    ),
                    width="stretch",
                )

            err_hour = deep.assign(
                hour_of_day=deep.index.hour,
                pv_err=deep["pv_hat"] - deep["pv"],
                load_err=deep["load_hat"] - deep["load"],
            )
            err_hour = (
                err_hour.groupby("hour_of_day", as_index=False)
                .agg(
                    pv_mae=("pv_err", lambda x: x.abs().mean()),
                    load_mae=("load_err", lambda x: x.abs().mean()),
                )
            )
            eh1, eh2 = st.columns(2)
            with eh1:
                st.markdown("**MAE PV theo giờ**")
                st.line_chart(err_hour.set_index("hour_of_day")[["pv_mae"]], height=220)
            with eh2:
                st.markdown("**MAE phụ tải theo giờ**")
                st.line_chart(err_hour.set_index("hour_of_day")[["load_mae"]], height=220)

            with st.expander("Phân bố sai số dự báo"):
                err_long = (
                    deep.assign(
                        pv_err=deep["pv_hat"] - deep["pv"],
                        load_err=deep["load_hat"] - deep["load"],
                    )
                    .reset_index()[["pv_err", "load_err"]]
                    .melt(var_name="Chuỗi", value_name="Sai số")
                )
                err_long["Chuỗi"] = err_long["Chuỗi"].map(
                    {"pv_err": "PV", "load_err": "Phụ tải"}
                )
                err_hist = (
                    alt.Chart(err_long)
                    .mark_bar(opacity=0.7)
                    .encode(
                        x=alt.X("Sai số:Q", bin=alt.Bin(maxbins=45), title="Sai số dự báo"),
                        y=alt.Y("count()", title="Số giờ"),
                        color=alt.Color("Chuỗi:N", title=None),
                        tooltip=[
                            alt.Tooltip("Chuỗi:N", title="Chuỗi"),
                            alt.Tooltip("count():Q", title="Số giờ"),
                        ],
                    )
                    .properties(height=260)
                )
                st.altair_chart(err_hist, width="stretch")

            st.markdown("### Cơ cấu biểu giá")
            bands = price_band_frame(deep)
            band_show = bands.copy()
            band_show["price"] = band_show["price"].map(lambda x: f"{x:,.0f} đ/kWh")
            band_show["load"] = band_show["load"].map(lambda x: f"{x:,.1f} kW")
            band_show["pv"] = band_show["pv"].map(lambda x: f"{x:,.1f} kW")
            band_show["share"] = band_show["share"].map(fmt_pct)
            st.dataframe(
                band_show.rename(
                    columns={
                        "band": "Bậc giá",
                        "hours": "Số giờ",
                        "price": "Giá TB",
                        "load": "Phụ tải TB",
                        "pv": "PV TB",
                        "share": "Tỷ trọng",
                    }
                ),
                hide_index=True,
                width="stretch",
            )
            band_chart = (
                alt.Chart(bands)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("band:N", sort=["Thấp điểm", "Bình thường", "Cao điểm"], title=None),
                    y=alt.Y("hours:Q", title="Số giờ"),
                    color=alt.Color(
                        "band:N",
                        scale=alt.Scale(
                            domain=["Thấp điểm", "Bình thường", "Cao điểm"],
                            range=["#0f766e", "#f59e0b", "#dc2626"],
                        ),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("band:N", title="Bậc giá"),
                        alt.Tooltip("hours:Q", title="Số giờ"),
                        alt.Tooltip("price:Q", title="Giá TB", format=",.0f"),
                        alt.Tooltip("share:Q", title="Tỷ trọng", format=".1%"),
                    ],
                )
                .properties(height=250)
            )
            st.altair_chart(band_chart, width="stretch")

            st.markdown("### Đường cong thời lượng")
            duration = pd.DataFrame(
                {
                    "percent": np.linspace(0, 100, len(deep)),
                    "load": np.sort(deep["load"].values)[::-1],
                    "pv": np.sort(deep["pv"].values)[::-1],
                    "price": np.sort(deep["price"].values)[::-1],
                }
            )
            dur_long = duration.melt(
                id_vars="percent",
                value_vars=["load", "pv"],
                var_name="Chuỗi",
                value_name="Giá trị",
            )
            dur_long["Chuỗi"] = dur_long["Chuỗi"].map(
                {"load": "Phụ tải", "pv": "PV"}
            )
            dur_chart = (
                alt.Chart(dur_long)
                .mark_line()
                .encode(
                    x=alt.X("percent:Q", title="Phần trăm thời gian (%)"),
                    y=alt.Y("Giá trị:Q", title="kW"),
                    color=alt.Color("Chuỗi:N", title=None),
                    tooltip=[
                        alt.Tooltip("percent:Q", title="% thời gian", format=".1f"),
                        alt.Tooltip("Chuỗi:N", title="Chuỗi"),
                        alt.Tooltip("Giá trị:Q", title="Giá trị", format=".2f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(dur_chart, width="stretch")
            price_dur = (
                alt.Chart(duration)
                .mark_area(color="#f59e0b", opacity=0.35)
                .encode(
                    x=alt.X("percent:Q", title="Phần trăm thời gian (%)"),
                    y=alt.Y("price:Q", title="Giá (đ/kWh)"),
                    tooltip=[
                        alt.Tooltip("percent:Q", title="% thời gian", format=".1f"),
                        alt.Tooltip("price:Q", title="Giá", format=",.0f"),
                    ],
                )
                .properties(height=220, title="Đường cong thời lượng giá")
            )
            st.altair_chart(price_dur, width="stretch")

            st.markdown("### Độ phủ và mùa vụ")
            cov = coverage_frame(deep)
            cov_heat = (
                alt.Chart(cov)
                .mark_rect()
                .encode(
                    x=alt.X("hour_of_day:O", title="Giờ trong ngày"),
                    y=alt.Y("month:N", title=None),
                    color=alt.Color(
                        "hours:Q",
                        scale=alt.Scale(scheme="tealblues"),
                        title="Số giờ",
                    ),
                    tooltip=[
                        alt.Tooltip("month:N", title="Tháng"),
                        alt.Tooltip("hour_of_day:O", title="Giờ"),
                        alt.Tooltip("hours:Q", title="Số giờ"),
                    ],
                )
                .properties(height=max(260, 24 * len(cov["month"].unique())))
            )
            st.altair_chart(cov_heat, width="stretch")
            st.caption("Ô trống/giá trị thấp cho thấy tháng hoặc giờ đó thiếu dữ liệu.")

            monthly_energy = deep.resample("MS").agg({"load": "sum", "pv": "sum"})
            st.markdown("**Sản lượng điện theo tháng (kWh)**")
            st.line_chart(monthly_energy, height=260)

            st.markdown("### Tương quan các tín hiệu")
            corr = deep[["load", "pv", "pv_hat", "load_hat", "price"]].corr().round(3)
            st.dataframe(corr, width="stretch")
            st.caption(
                "PV và pv_hat tương quan rất cao; load_hat là persistence nên tương quan "
                "với load thấp hơn PV. Điều này giải thích vì sao tác tử dùng rule prior "
                "ổn định hơn tác tử phụ thuộc mạnh vào dự báo."
            )

            st.download_button(
                "Tải chỉ số dự báo (CSV)",
                data=fm.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"forecast_metrics_{d_start}_{d_end}.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # Tab 7: Mô hình & siêu tham số
    # ------------------------------------------------------------------
    with tabs[6]:
        st.subheader("Mô hình, tuning và giới hạn")
        st.caption(
            "Thông tin lấy từ `docs/MODEL_CARD.md`, `results/best_configs.json`, "
            "`results/bc_metrics.json` và `results/val_tuning.csv`."
        )
        configs = load_best_configs()
        bc = load_bc_metrics()
        tuning = load_val_tuning()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Tác tử RL", f"{rl['algo'].nunique()}")
        m2.metric("Tổng seed-runs", f"{len(rl)}")
        m3.metric("BC samples", f"{int(bc.get('samples', 0)):,}" if bc else "—")
        m4.metric(
            "BC val MSE",
            f"{float(bc.get('val_mse', 0.0)):.4f}" if bc else "—",
        )

        st.markdown("### Kiến trúc và tín hiệu")
        st.dataframe(
            pd.DataFrame(
                [
                    ("Không gian quan sát", "19 chiều liên tục: SoC, giờ, cuối tuần, giá, load, PV, 6 giờ tới của load (persistence) và PV (oracle có nhiễu)"),
                    ("Hành động", "1 chiều liên tục trong [-1, 1]; p_cmd = a · P_max, p > 0 là sạc"),
                    ("Mạng", "MLP 64–64 Tanh cho policy/value (PPO tự cài, BC); MlpPolicy cho SB3"),
                    ("Reward", "Âm chi phí đã hiệu chỉnh: cost − v_term · ΔSoC, chia r_scale"),
                    ("Residual PPO", "a_env = clip(a_rule + 0.25 · a_θ, -1, 1); a_θ = 0 trùng rule"),
                    ("PPO + BC", "BC từ 400 episode rule có nhiễu 0.05, sau đó PPO tinh chỉnh 300k bước"),
                    ("Dữ liệu", "CU-BEMS + Open-Meteo; train/val/test chia theo thời gian, test 17/09/2019 10:00–31/12/2019 23:00"),
                ],
                columns=["Thành phần", "Mô tả"],
            ),
            hide_index=True,
            width="stretch",
        )

        st.markdown("### Cấu hình tốt nhất sau tuning")
        cfg_rows = []
        for algo, cfg in configs.items():
            lr = cfg.get("learning_rate")
            tf = cfg.get("train_freq")
            steps = cfg.get("steps")
            val_cost = cfg.get("val_adj_cost")
            val_saving = cfg.get("val_saving_vs_nobat")
            cfg_rows.append(
                {
                    "Tác tử": ALGO_LABELS.get(algo, algo),
                    "Bước tuning": f"{int(steps):,}" if steps is not None else "—",
                    "val_adj_cost": fmt_cost(val_cost) if val_cost is not None else "—",
                    "val_saving": fmt_pct(val_saving) if val_saving is not None else "—",
                    "clip_range": (
                        f"{cfg['clip_range']:.2f}" if cfg.get("clip_range") is not None else "—"
                    ),
                    "ent_coef": (
                        f"{cfg['ent_coef']:.2f}" if cfg.get("ent_coef") is not None else "—"
                    ),
                    "learning_rate": f"{lr:.0e}" if lr is not None else "—",
                    "train_freq": f"{tf:g}" if tf is not None else "—",
                }
            )
        if cfg_rows:
            st.dataframe(pd.DataFrame(cfg_rows), hide_index=True, width="stretch")
        else:
            st.info("Chưa có `results/best_configs.json`.")

        st.markdown("### Grid tuning trên validation")
        if tuning.empty:
            st.info("Chưa có `results/val_tuning.csv`.")
        else:
            tune_show = tuning.copy()
            tune_show["algo"] = tune_show["algo"].map(lambda x: ALGO_LABELS.get(x, x))
            tune_show["steps"] = tune_show["steps"].map(lambda x: f"{int(x):,}")
            tune_show["val_adj_cost"] = tune_show["val_adj_cost"].map(fmt_cost)
            tune_show["val_saving_vs_nobat"] = tune_show[
                "val_saving_vs_nobat"
            ].map(fmt_pct)
            for col in ["clip_range", "ent_coef", "learning_rate", "train_freq"]:
                tune_show[col] = tune_show[col].map(
                    lambda x: "—" if pd.isna(x) else f"{x:g}"
                )
            st.dataframe(tune_show, hide_index=True, width="stretch")

            tune_chart_df = tuning.copy()
            tune_chart_df["label"] = tune_chart_df["algo"].map(
                lambda x: ALGO_LABELS.get(x, x)
            )
            tune_chart = (
                alt.Chart(tune_chart_df)
                .mark_circle(size=110, opacity=0.8)
                .encode(
                    x=alt.X("val_adj_cost:Q", title="val_adj_cost"),
                    y=alt.Y(
                        "label:N",
                        sort=[ALGO_LABELS[a] for a in ["custom_ppo", "ppo", "sac"]],
                        title=None,
                    ),
                    color=alt.Color("label:N", legend=None),
                    tooltip=[
                        alt.Tooltip("label:N", title="Tác tử"),
                        alt.Tooltip("steps:Q", title="Bước"),
                        alt.Tooltip("val_adj_cost:Q", title="val_adj_cost", format=".3e"),
                        alt.Tooltip("val_saving_vs_nobat:Q", title="Tiết kiệm", format=".2%"),
                    ],
                )
                .properties(height=240)
            )
            st.altair_chart(tune_chart, width="stretch")
            st.caption("Mỗi điểm là một cấu hình trong grid tuning; thấp hơn là tốt hơn.")

        st.markdown("### BC learning curve")
        if bc and bc.get("history"):
            hist = pd.DataFrame(bc["history"])
            st.line_chart(hist.set_index("epoch")[["train_mse", "val_mse"]], height=260)
            st.caption(
                f"BC dùng {int(bc.get('samples', 0)):,} mẫu / {int(bc.get('episodes', 0))} episode; "
                f"val_adj_cost = {fmt_cost(float(bc.get('val_adj_cost', 0.0)))}."
            )
        else:
            st.info("Chưa có lịch sử huấn luyện BC.")

        st.markdown("### Ngân sách huấn luyện")
        st.dataframe(
            pd.DataFrame(
                [
                    ("PPO tự cài", "300.000 bước", "5 seed", "Tuning 30k bước"),
                    ("PPO/SB3", "300.000 bước", "5 seed", "Tuning 30k bước"),
                    ("SAC/SB3", "150.000 bước", "5 seed", "Tuning 20k bước"),
                    ("PPO residual", "300.000 bước", "5 seed", "Rule prior + residual"),
                    ("PPO + BC", "300.000 bước", "5 seed", "BC 400 episode + PPO"),
                ],
                columns=["Tác tử", "Ngân sách", "Số seed", "Ghi chú"],
            ),
            hide_index=True,
            width="stretch",
        )

        st.markdown("### Giới hạn cần đọc cùng kết quả")
        st.markdown(
            """
- Dữ liệu thời tiết là tái phân tích Open-Meteo, không phải cảm biến bức xạ tại chỗ.
- Phụ tải CU-BEMS là tòa nhà trường đại học ở Bangkok; đề tài giả định chuyển bối cảnh
  sang khách hàng kinh doanh ≥ 22 kV để áp biểu giá TOU.
- `pv_hat` là **oracle forecast có nhiễu**, không phải dự báo nhân quả. Kết quả là
  upper bound theo chất lượng dự báo; muốn đánh giá triển khai thực tế cần thay bằng
  persistence/AR/Open-Meteo historical forecast và đánh giá rolling-origin.
- Chuỗi train có 9 khoảng trống >1 giờ (lớn nhất 469 giờ, tức 468 giờ thiếu dữ liệu); test 2019 liên tục.
- Residual/BC dùng rule prior dựa trên load/PV hiện tại, không dùng dự báo tương lai.
  Vì vậy kết quả chứng minh hiệu quả của hybrid rule + RL, không chứng minh policy
  khai thác tốt tín hiệu dự báo.
- Custom PPO dùng xấp xỉ bootstrap truncation giữa buffer; chỉ nên xem là baseline
  tham khảo, không dùng cho kết luận chính.
- Đường cong học còn tăng ở cuối huấn luyện; chưa nên đọc kết quả trung bình như
  trạng thái đã hội tụ.
- Giá 2026 là đánh giá zero-shot, chưa huấn luyện lại; MPC vượt residual/BC trong
  kịch bản này.
"""
        )

    # ------------------------------------------------------------------
    # Tab 8: Quản trị
    # ------------------------------------------------------------------
    with tabs[7]:
        st.subheader("Quản trị vận hành")
        st.caption(
            "Khu vực kiểm tra dữ liệu, kết quả, môi trường chạy và tải xuống. "
            "Trang chỉ đọc, không sửa nội dung repo."
        )
        if admin_login_panel():
            render_admin(hourly, base, rl)

    st.markdown("---")
    st.caption(
        "Dashboard tổng quan · Dữ liệu và kết quả lấy từ repo · "
        "Không dùng số liệu giả cho phần báo cáo."
    )


main()
