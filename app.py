import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import gradio as gr
import gradio.themes as themes
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# Configuration & Model Definition
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR = "saved_models"

RAW_ATTRS = ['Battery Voltage [V]', 'Battery Current [A]', 'Battery Temperature [C]']
TARGET_COL = 'SoC [%]'
FEATURE_COLS = [
    'Battery Voltage [V]',
    'Battery Current [A]',
    'Battery Temperature [C]',
    'Power [W]',
    'dV',
    'dI',
    'V_roll_mean',
    'Cumulative_Ah',
]
INPUT_SIZE = len(FEATURE_COLS)  # 8
DT_FALLBACK = 0.1
HIDDEN_SIZE = 128
NUM_LAYERS = 1
DROPOUT = 0.2
N_STEPS = 20
ROLL_WINDOW = 10
INFER_BATCH_SIZE = 1024

MODEL_CHOICES = ["RNN", "LSTM", "GRU", "Ensemble (Equal)", "Ensemble (Inv-MSE)"]


class SoCRecurrentModel(nn.Module):
    def __init__(self, model_type: str, input_size: int = INPUT_SIZE, hidden_size: int = HIDDEN_SIZE, num_layers: int = NUM_LAYERS, dropout: float = DROPOUT):
        super().__init__()
        self.model_type = model_type.upper()
        rnn_dropout = dropout if num_layers > 1 else 0.0

        if self.model_type == "RNN":
            self.rnn = nn.RNN(input_size, hidden_size, num_layers=num_layers, batch_first=True, nonlinearity="tanh", dropout=rnn_dropout)
        elif self.model_type == "LSTM":
            self.rnn = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=rnn_dropout)
        elif self.model_type == "GRU":
            self.rnn = nn.GRU(input_size, hidden_size, num_layers=num_layers, batch_first=True, dropout=rnn_dropout)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


# Loading Scalers, Ensemble Weights & Models
x_scaler = joblib.load(os.path.join(SAVE_DIR, "x_scaler.joblib"))
y_scaler = joblib.load(os.path.join(SAVE_DIR, "y_scaler.joblib"))

ens_cfg_path = os.path.join(SAVE_DIR, "ensemble_config.joblib")
if os.path.exists(ens_cfg_path):
    ens_cfg = joblib.load(ens_cfg_path)
    inv_weights = np.array(ens_cfg["weights"], dtype=np.float64)
else:
    inv_weights = np.array([1/3, 1/3, 1/3], dtype=np.float64)

models = {}
for m_type in ["RNN", "LSTM", "GRU"]:
    m = SoCRecurrentModel(model_type=m_type).to(DEVICE)
    ckpt_path = os.path.join(SAVE_DIR, f"best_{m_type.lower()}_soc.pth")
    m.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    m.eval()
    models[m_type] = m


# Defining Helper Functions
def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Normalize any encoding variant of Battery Temperature column
    df = df.rename(columns={
        col: 'Battery Temperature [C]'
        for col in df.columns
        if col.startswith('Battery Temperature [')
    })

    missing = [c for c in RAW_ATTRS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {missing}")

    if 'Time [s]' in df.columns:
        t_sec = pd.to_numeric(df['Time [s]'], errors='coerce').bfill().ffill()
        dt = t_sec.diff().fillna(0.0).clip(lower=0.0)
    else:
        dt = pd.Series(DT_FALLBACK, index=df.index)
        dt.iloc[0] = 0.0

    df = df.bfill().ffill()
    v = df['Battery Voltage [V]']
    i = df['Battery Current [A]']

    df['Power [W]'] = v * i
    df['dV'] = v.diff().fillna(0.0)
    df['dI'] = i.diff().fillna(0.0)
    df['V_roll_mean'] = v.rolling(window=ROLL_WINDOW, min_periods=1).mean()
    df['Cumulative_Ah'] = (i * dt / 3600.0).cumsum()
    return df


def predict_batch(model: nn.Module, X_np: np.ndarray, soc0: float = 0.0) -> np.ndarray:
    preds = []
    with torch.no_grad():
        for start in range(0, len(X_np), INFER_BATCH_SIZE):
            bx = torch.from_numpy(X_np[start : start + INFER_BATCH_SIZE]).to(DEVICE)
            preds.append(model(bx).cpu().numpy())
    dsoc = y_scaler.inverse_transform(np.vstack(preds)).ravel()
    return np.clip(soc0 + dsoc, 0.0, 100.0)


def apply_ema(arr: np.ndarray, span: int) -> np.ndarray:
    if span <= 1:
        return arr
    return pd.Series(arr).ewm(span=int(span), adjust=False).mean().to_numpy(dtype=np.float32)


# Tab 1: Single-Point Prediction
def predict_single(model_choice: str, voltage: float, current: float, temperature: float, soc0: float):
    # Steady-state approximation: repeat the same reading N_STEPS times with dV=0, dI=0, Cumulative_Ah=0
    row = np.array([[
        voltage,
        current,
        temperature,
        voltage * current,  # Power [W]
        0.0,                # dV
        0.0,                # dI
        voltage,            # V_roll_mean
        0.0,                # Cumulative_Ah
    ]], dtype=np.float32)

    scaled_row = x_scaler.transform(row)
    seq = np.repeat(scaled_row[np.newaxis, :, :], N_STEPS, axis=1)  # (1, N_STEPS, 8)

    p_rnn = float(predict_batch(models["RNN"], seq, soc0=soc0)[0])
    p_lstm = float(predict_batch(models["LSTM"], seq, soc0=soc0)[0])
    p_gru = float(predict_batch(models["GRU"], seq, soc0=soc0)[0])

    preds_map = {
        "RNN": p_rnn,
        "LSTM": p_lstm,
        "GRU": p_gru,
        "Ensemble (Equal)": (p_rnn + p_lstm + p_gru) / 3.0,
        "Ensemble (Inv-MSE)": float(inv_weights[0] * p_rnn + inv_weights[1] * p_lstm + inv_weights[2] * p_gru),
    }

    selected = preds_map[model_choice]
    breakdown = pd.DataFrame([
        {"Model": k, "Predicted SoC (%)": round(v, 2)} for k, v in preds_map.items()
    ])
    return f"{selected:.2f}%", breakdown


# Tab 2: Trip CSV Evaluation & Plots
def evaluate_trip_csv(file_obj, focus_model: str, ema_span: int):
    if file_obj is None:
        return "Please upload a trip CSV file.", None, None, None, None, None

    plt.close("all")

    file_path = file_obj.name if hasattr(file_obj, "name") else file_obj
    raw_df = pd.read_csv(file_path)
    df = add_physics_features(raw_df)

    has_target = TARGET_COL in df.columns
    if len(df) <= N_STEPS:
        return f"Trip CSV must have more than {N_STEPS} rows (got {len(df)}).", None, None, None, None, None

    soc0 = float(df[TARGET_COL].iloc[0]) if has_target else 100.0

    x_scaled = x_scaler.transform(df[FEATURE_COLS].values.astype(np.float32))
    X_seq = np.array([x_scaled[i : i + N_STEPS] for i in range(len(df) - N_STEPS)], dtype=np.float32)

    p_rnn = predict_batch(models["RNN"], X_seq, soc0=soc0)
    p_lstm = predict_batch(models["LSTM"], X_seq, soc0=soc0)
    p_gru = predict_batch(models["GRU"], X_seq, soc0=soc0)
    p_eq = (p_rnn + p_lstm + p_gru) / 3.0
    p_inv = inv_weights[0] * p_rnn + inv_weights[1] * p_lstm + inv_weights[2] * p_gru

    all_preds = {
        "RNN": p_rnn,
        "LSTM": p_lstm,
        "GRU": p_gru,
        "Ensemble (Equal)": p_eq,
        "Ensemble (Inv-MSE)": p_inv,
    }

    ema_span = int(ema_span)
    if ema_span > 1:
        all_preds = {k: apply_ema(v, ema_span) for k, v in all_preds.items()}

    smooth_label = f" | EMA Span: `{ema_span}`" if ema_span > 1 else " | Raw (No Smoothing)"

    t = np.arange(N_STEPS, len(df))
    trip_name = os.path.basename(file_path)

    # --- Plot 1: SoC Curve Over Time ---
    fig_curve, ax = plt.subplots(figsize=(10, 4.2))
    y_true = np.array([], dtype=np.float32)
    if has_target:
        y_true = np.asarray(df[TARGET_COL].iloc[N_STEPS:], dtype=np.float32)
        ax.plot(t, y_true, label="Actual SoC", color="black", linewidth=2.2, alpha=0.85)
    for name, pred in all_preds.items():
        if name == focus_model:
            ax.plot(t, pred, label=f"{name} (Selected)", linewidth=2.0, linestyle="-")
        else:
            ax.plot(t, pred, label=name, linewidth=1.1, alpha=0.5, linestyle="--")
    title_suffix = f" [EMA={ema_span}]" if ema_span > 1 else ""
    ax.set_title(f"SoC Prediction Curve — {trip_name}{title_suffix}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Timestep")
    ax.set_ylabel("SoC (%)")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="best", fontsize=8)
    fig_curve.tight_layout()

    if not has_target:
        status = (
            f"Predicted {len(X_seq):,} timesteps for **{trip_name}** "
            f"(assumed `SoC(0)={soc0:.1f}%`{smooth_label}). (No `SoC [%]` column found, so metrics/error plots are skipped.)"
        )
        return status, pd.DataFrame(), fig_curve, None, None, None

    # --- Metrics Table ---
    rows = []
    for name, pred in all_preds.items():
        mse = mean_squared_error(y_true, pred)
        rmse = float(np.sqrt(mse))
        mae = mean_absolute_error(y_true, pred)
        r2 = r2_score(y_true, pred)
        rows.append({
            "Model": name,
            "MSE": round(mse, 4),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "R²": round(r2, 6),
        })
    metrics_df = pd.DataFrame(rows)

    # --- Plot 2: Residuals Over Time (Focus Model) ---
    focus_pred = all_preds[focus_model]
    residuals = focus_pred - y_true
    fig_res, ax_r = plt.subplots(figsize=(10, 3.8))
    ax_r.plot(t, residuals, color="#2563eb", linewidth=1.2, alpha=0.85, label="Predicted - Actual")
    ax_r.axhline(0, color="black", linestyle="--", linewidth=1.0)
    ax_r.set_title(f"Residual Error Over Time — {focus_model} ({trip_name}){title_suffix}", fontsize=14, fontweight="bold")
    ax_r.set_xlabel("Timestep")
    ax_r.set_ylabel("Error (SoC %)")
    ax_r.grid(True, linestyle="--", alpha=0.45)
    ax_r.legend(loc="best", fontsize=8)
    fig_res.tight_layout()

    # --- Plot 3: Actual vs. Predicted Parity Scatter (Focus Model) ---
    fig_scat, ax_s = plt.subplots(figsize=(5.5, 4.8))
    step = max(1, len(y_true) // 4000)
    ax_s.scatter(y_true[::step], focus_pred[::step], s=10, alpha=0.35, color="#0284c7", label=focus_model)
    low = min(y_true.min(), focus_pred.min())
    high = max(y_true.max(), focus_pred.max())
    ax_s.plot([low, high], [low, high], color="#dc2626", linestyle="--", linewidth=1.5, label="Ideal (y = x)")
    ax_s.set_title(f"Actual vs. Predicted — {focus_model}", fontsize=14, fontweight="bold")
    ax_s.set_xlabel("Actual SoC (%)")
    ax_s.set_ylabel("Predicted SoC (%)")
    ax_s.grid(True, linestyle="--", alpha=0.45)
    ax_s.legend(loc="best", fontsize=8)
    fig_scat.tight_layout()

    # --- Plot 4: Model Comparison Bar Chart (RMSE & MAE) ---
    fig_bar, ax_b = plt.subplots(figsize=(7.5, 5))
    x = np.arange(len(metrics_df))
    w = 0.36
    ax_b.bar(x - w / 2, metrics_df["RMSE"], width=w, label="RMSE", color="#2563eb")
    ax_b.bar(x + w / 2, metrics_df["MAE"], width=w, label="MAE", color="#93c5fd")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(metrics_df["Model"], rotation=45, ha="right")
    ax_b.set_ylabel("Error")
    ax_b.set_title(f"Model Error Comparison — {trip_name}", fontsize=14, fontweight="bold")
    ax_b.grid(axis="y", linestyle="--", alpha=0.45)
    ax_b.legend()
    fig_bar.tight_layout()

    status = (
        f"Evaluated **{trip_name}** ({len(X_seq):,} windowed sequences, `N_STEPS={N_STEPS}`, `SoC(0)={soc0:.2f}%`{smooth_label}). "
        f"Inverse-MSE Weights → RNN: `{inv_weights[0]:.3f}`, LSTM: `{inv_weights[1]:.3f}`, GRU: `{inv_weights[2]:.3f}`"
    )
    return status, metrics_df, fig_curve, fig_res, fig_scat, fig_bar


# Theme & Styling
soc_theme = themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
    text_size=themes.sizes.text_lg,
    font=[themes.GoogleFont("DM Sans"), "ui-sans-serif", "system-ui", "sans-serif"],
    font_mono=[themes.GoogleFont("IBM Plex Mono"), "ui-monospace", "monospace"],
)

custom_css = """
.gradio-container {
    max-width: 96% !important;
    width: 96% !important;
    margin: 0 auto !important;
    padding-left: 12px !important;
    padding-right: 12px !important;
}
h1 {
    font-size: 2.15rem !important;
    letter-spacing: -0.02em;
}
table {
    font-size: 1rem !important;
}
table th,
table td,
table th .cell-wrap,
table td .cell-wrap,
.table-wrap th,
.table-wrap td {
    text-align: center !important;
    justify-content: center !important;
}
"""


# Build & Launch Gradio UI
with gr.Blocks(title="EV Li-ion Battery SoC Predictor") as demo:
    gr.Markdown(
        "# EV Li-ion Battery SoC Predictor\n"
        "PyTorch **RNN, LSTM, GRU**, and **Ensembles** trained with 8 physics-informed features "
        "(`V`, `I`, `T`, `Power`, `dV`, `dI`, `V_roll_mean`, `Cumulative_Ah`), a 20-step lookback window, "
        "and relative **ΔSoC** prediction anchored to starting `SoC(0)`."
    )

    with gr.Tab("Single-Point Prediction"):
        gr.Markdown(
            "> *Note:* Because the models expect a 20-step history and predict `ΔSoC` relative to `SoC(0)`, "
            "single-point mode uses a steady-state approximation (`dV = 0`, `dI = 0`, `Cumulative_Ah = 0`, repeated 20 times). "
            "Use the **Trip CSV Evaluation** tab for full temporal accuracy."
        )
        with gr.Row():
            with gr.Column():
                sp_model = gr.Dropdown(choices=MODEL_CHOICES, value="RNN", label="Select Model")
                sp_v = gr.Number(value=376.0, label="Battery Voltage [V]")
                sp_i = gr.Number(value=-21.8, label="Battery Current [A]")
                sp_t = gr.Number(value=16.7, label="Battery Temperature [C]")
                sp_soc0 = gr.Number(value=80.0, label="Starting SoC (%)")
                sp_btn = gr.Button("Predict SoC", variant="primary")
            with gr.Column():
                sp_out = gr.Textbox(label="Selected Model Predicted SoC (%)")
                sp_table = gr.Dataframe(label="All Models Comparison", interactive=False)

        sp_btn.click(
            fn=predict_single,
            inputs=[sp_model, sp_v, sp_i, sp_t, sp_soc0],
            outputs=[sp_out, sp_table],
        )

    with gr.Tab("Trip CSV Evaluation"):
        with gr.Row():
            csv_file = gr.File(label="Upload Trip CSV", file_types=[".csv"])
            with gr.Column():
                focus_dropdown = gr.Dropdown(
                    choices=MODEL_CHOICES,
                    value="Ensemble (Inv-MSE)",
                    label="Focus Model (highlighted in curves & used for residuals/scatter)",
                )
                ema_slider = gr.Slider(
                    minimum=0,
                    maximum=200,
                    value=0,
                    step=5,
                    label="EMA Smoothing Span (0 = Off)",
                )
        eval_btn = gr.Button("Run Evaluation", variant="primary")
        eval_status = gr.Markdown()
        eval_metrics = gr.Dataframe(label="Performance Metrics", interactive=False)

        plot_curve = gr.Plot(show_label=False)
        plot_residuals = gr.Plot(show_label=False)
        with gr.Row():
            plot_scatter = gr.Plot(show_label=False)
            plot_bar = gr.Plot(show_label=False)

        eval_btn.click(
            fn=evaluate_trip_csv,
            inputs=[csv_file, focus_dropdown, ema_slider],
            outputs=[eval_status, eval_metrics, plot_curve, plot_residuals, plot_scatter, plot_bar],
        )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        pwa=True,
        theme=soc_theme,
        css=custom_css,
    )