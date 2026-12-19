# Lithium-Ion Battery SoC Prediction Using Deep Learning

Designed **Vanilla RNN**, **LSTM**, and **GRU** models to predict the State of Charge (SoC) of a lithium-ion battery in an electric vehicle—covering both the original **Keras baseline** and an updated **PyTorch pipeline** with physics-informed feature engineering, relative **ΔSoC** modeling, model ensembling, and an interactive **Gradio web app**.

<details>
<summary><b>Click to expand the repository structure</b></summary>

<br>

- **`saved_models/`**
  - `best_rnn_soc.pth` — Trained PyTorch RNN weights
  - `best_lstm_soc.pth` — Trained PyTorch LSTM weights
  - `best_gru_soc.pth` — Trained PyTorch GRU weights
  - `x_scaler.joblib` — `MinMaxScaler` for 8 input features
  - `y_scaler.joblib` — `MinMaxScaler` for ΔSoC target
  - `ensemble_config.joblib` — Inverse-MSE ensemble weights & metadata
  - `loss_curves_all_models.png` — Train vs. validation Huber loss curves
  - `val_loss_comparison.png` — Validation loss comparison plot
- **`train_test/`** *(Original Keras baseline notebooks)*
  - `GRU_SoC_Layers_Final.ipynb` — Optimal No. of Hidden Layer(s) for GRU
  - `GRU_SoC_Nodes_Final.ipynb` — Optimal No. of HL Nodes for GRU
  - `LSTM_SoC_Layers_Final.ipynb` — Optimal No. of Hidden Layer(s) for LSTM
  - `LSTM_SoC_Nodes_Final.ipynb` — Optimal No. of HL Nodes for LSTM
  - `RNN_SoC_Layers_Final.ipynb` — Optimal No. of Hidden Layer(s) for RNN
  - `RNN_SoC_Nodes_Final.ipynb` — Optimal No. of HL Nodes for RNN
- `EDA_AB.ipynb` — Combined EDA for Category A & B trips
- `EDA_CategoryA.ipynb` — EDA for Category A trips (summer)
- `EDA_CategoryB.ipynb` — EDA for Category B trips (winter)
- `PyTorch_RNN_LSTM_GRU.ipynb` — 8-feature PyTorch ΔSoC training & ensembling
- `app.py` — Interactive Gradio dashboard
- `requirements.txt` — Python dependencies
- `.gitignore` — Excludes `dataset/` and cache files
- `README.md` — Project documentation

</details>

## Dataset Description
The dataset contains real driving trip recordings from a BMW i3 EV, originally sourced from IEEE Dataport and published on Kaggle.

[BATTERY AND HEATING DATA IN REAL DRIVING CYCLES (Kaggle)](https://www.kaggle.com/datasets/atechnohazard/battery-and-heating-data-in-real-driving-cycles)

<table>
  <thead>
    <tr>
      <th align="center" colspan="2">Generic Description of Dataset</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">Number of trips</td>
      <td align="center"><code>70</code></td>
    </tr>
    <tr>
      <td align="center">Number of categories</td>
      <td align="center"><code>2</code></td>
    </tr>
    <tr>
      <td align="center">Number of trips in category A (summer)</td>
      <td align="center"><code>32</code></td>
    </tr>
    <tr>
      <td align="center">Number of trips in category B (winter)</td>
      <td align="center"><code>38</code></td>
    </tr>
    <tr>
      <td align="center">Total number of samples</td>
      <td align="center"><code>10,94,793</code></td>
    </tr>
    <tr>
      <td align="center">Number of samples in category A</td>
      <td align="center"><code>4,67,701</code></td>
    </tr>
    <tr>
      <td align="center">Number of samples in category B</td>
      <td align="center"><code>6,27,092</code></td>
    </tr>
  </tbody>
</table>

## Keras Baseline (Original Implementation)
The initial implementation used Keras `Sequential` models (`SimpleRNN`, `LSTM`, `GRU`, and `Dense` layers) trained on **3 raw input features** (`Battery Voltage`, `Battery Current`, and `Battery Temperature`) normalized to `[-1, 1]` with `MinMaxScaler`:
- **Dataset split:** 35 trips (16 Category A, 19 Category B; 5,38,214 samples split 80/20 into train/validation) and 12 unseen test trips (6 per category)
- **Activations:** `tanh` for hidden layers, `linear` for the output layer
- **Optimization:** `MSE` loss, `SGD` optimizer (`lr = 0.025`), trained for `100` epochs with batch size `512`
- **Model selection:** Layer count and node counts tuned per architecture via `train_test/` notebooks

## PyTorch Pipeline (Updated Implementation)
`PyTorch_RNN_LSTM_GRU.ipynb` upgrades the modeling workflow with sequence windowing, physics-informed feature engineering, relative **ΔSoC** estimation, and multi-model ensembling.

### Preprocessing & Physics-Informed Features
- **Stratified trip-level split:** 35 trips split 80/20 by trip category (`TripA` / `TripB`), with sequences built strictly within trip boundaries to prevent cross-trip leakage
- **Scaling:** `MinMaxScaler(feature_range=(-1, 1))` fit exclusively on training trips
- **Lookback window:** `20` timesteps (`N_STEPS = 20`)
- **8 Input Features:**
  - Raw sensors: `Battery Voltage [V]`, `Battery Current [A]`, `Battery Temperature [C]`
  - Derived physics-informed features: `Power [W]` (`V × I`), `dV` (voltage step difference), `dI` (current step difference), `V_roll_mean` (10-step rolling mean voltage), and `Cumulative_Ah` (`∫ I dt / 3600` computed per trip using `Time [s]` deltas)
- **Target formulation:** Relative SoC drop **`ΔSoC = SoC(t) - SoC(0)`**, anchored back to the trip's starting `SoC(0)` at inference/evaluation to eliminate vertical bias on unseen trips

### Architecture, Training & Ensembling
- **Models:** 2-layer `RNN`, `LSTM`, and `GRU` (`hidden_size = 64`, `dropout = 0.2`) followed by a linear regression head
- **Training setup:** `HuberLoss(delta=1.0)`, `Adam` optimizer (`lr = 5e-4`, `weight_decay = 1e-4`), gradient clipping (`max_norm = 1.0`), `ReduceLROnPlateau` (`factor = 0.5`, `patience = 4`), and early stopping (`patience = 10`)
- **Ensembles:** Combines all three trained models using both **Equal-Weight** and **Inverse-MSE Weighted** averaging (`saved_models/ensemble_config.joblib`)

## Interactive Gradio Web App
`app.py` serves all three PyTorch models and both ensembles in a browser dashboard with two tabs:
- **Single-Point Prediction:** Estimates SoC from a single `(V, I, T)` reading and a user-specified starting `SoC(0)` using a steady-state approximation (`dV = 0`, `dI = 0`, `Cumulative_Ah = 0`), displaying a side-by-side comparison across all five model options.
- **Trip CSV Evaluation:** Accepts any uploaded trip `.csv` file, computes all 8 physics-informed features, anchors predictions to `SoC(0)`, and includes an optional causal **EMA Smoothing Span** slider (`0–200`) to reduce high-frequency jitter. Outputs include:
  - Performance metrics table (`MSE`, `RMSE`, `MAE`, `R²`)
  - Actual vs. Predicted SoC curve
  - Residual error plot over time
  - Actual vs. Predicted parity scatter plot
  - Model RMSE & MAE comparison bar chart

### Running the App Locally
```bash
pip install -r requirements.txt
python app.py
