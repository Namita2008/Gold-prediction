"""Streamlit dashboard for the saved Gold Price ARIMA model.

This app loads gold_arima_model.pkl and model_metadata.json from the same
folder. It does NOT load or require the original CSV dataset at runtime.
"""

import json
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from statsmodels.tsa.arima.model import ARIMAResults

warnings.filterwarnings("ignore")

# -----------------------------------------------------------------------------
# 1. FILE LOCATIONS
# -----------------------------------------------------------------------------
# Keep app.py, gold_arima_model.pkl, and model_metadata.json in one folder.
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "gold_arima_model.pkl"
METADATA_PATH = PROJECT_DIR / "model_metadata.json"

st.set_page_config(
    page_title="Gold Price Prediction Dashboard",
    page_icon="📈",
    layout="wide",
)


# -----------------------------------------------------------------------------
# 2. LOAD THE ALREADY-TRAINED MODEL
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading your trained ARIMA model...")
def load_trained_model(model_path: str, metadata_path: str):
    """Load the saved Statsmodels model and its metadata (no CSV required)."""
    model_file = Path(model_path)
    metadata_file = Path(metadata_path)

    if not model_file.is_file():
        raise FileNotFoundError(
            f"Trained model was not found: {model_file.name}. "
            "Run the training code in your notebook once to create it."
        )

    if not metadata_file.is_file():
        raise FileNotFoundError(
            f"Model metadata was not found: {metadata_file.name}. "
            "Run the training code in your notebook once to create it."
        )

    trained_model = ARIMAResults.load(str(model_file))
    with metadata_file.open("r", encoding="utf-8") as file:
        model_metadata = json.load(file)

    if "last_date" not in model_metadata:
        raise ValueError("model_metadata.json does not contain 'last_date'.")

    return trained_model, model_metadata


# -----------------------------------------------------------------------------
# 3. LIVE DATE AND TIME (INDIA)
# -----------------------------------------------------------------------------
def show_live_india_clock():
    """Show a live clock that updates every second in Asia/Kolkata time."""
    components.html(
        """
        <div id="india-clock" style="font-family:Arial,sans-serif; text-align:right; padding:6px 0;">
            Loading India date and time...
        </div>
        <script>
        function updateIndiaClock() {
            const now = new Date();
            const dateText = new Intl.DateTimeFormat('en-IN', {
                timeZone: 'Asia/Kolkata',
                weekday: 'long', day: '2-digit', month: 'long', year: 'numeric'
            }).format(now);
            const timeText = new Intl.DateTimeFormat('en-IN', {
                timeZone: 'Asia/Kolkata',
                hour: '2-digit', minute: '2-digit', second: '2-digit',
                hour12: true
            }).format(now);
            document.getElementById('india-clock').innerHTML =
                '<div style="font-size:13px;color:#777">CURRENT DATE & TIME (IST)</div>' +
                '<div style="font-size:17px;font-weight:600">' + dateText + '</div>' +
                '<div style="font-size:20px;font-weight:700">' + timeText + '</div>';
        }
        updateIndiaClock();
        setInterval(updateIndiaClock, 1000);
        </script>
        """,
        height=88,
        scrolling=False,
    )


# -----------------------------------------------------------------------------
# 4. FORECAST USING THE SAVED MODEL
# -----------------------------------------------------------------------------
def create_forecast(trained_model, model_metadata, forecast_months: int):
    """Forecast in log scale, then convert price and confidence limits back."""
    forecast_result = trained_model.get_forecast(steps=forecast_months)

    # The training notebook used log(Price), so convert forecasts with exp().
    log_predictions = np.asarray(forecast_result.predicted_mean, dtype=float)
    confidence = np.asarray(forecast_result.conf_int(alpha=0.05), dtype=float)

    predicted_prices = np.exp(log_predictions)
    lower_95 = np.exp(confidence[:, 0])
    upper_95 = np.exp(confidence[:, 1])

    last_training_month = pd.to_datetime(
        model_metadata["last_date"], format="%Y-%m", errors="raise"
    )
    future_dates = pd.date_range(
        start=last_training_month + pd.offsets.MonthBegin(1),
        periods=forecast_months,
        freq="MS",
    )

    return pd.DataFrame(
        {
            "Month": future_dates.strftime("%Y-%m"),
            "Predicted Price": predicted_prices,
            "Lower 95% CI": lower_95,
            "Upper 95% CI": upper_95,
        }
    )


# -----------------------------------------------------------------------------
# 5. DASHBOARD UI
# -----------------------------------------------------------------------------
left, right = st.columns([3, 1])
with left:
    st.title("📈 Gold Price Prediction Dashboard")
    st.caption("Forecasts are generated using your saved ARIMA model.")
with right:
    show_live_india_clock()

st.divider()

# A manual reload button is useful after retraining the model while the app is open.
if st.button("🔄 Reload trained model"):
    load_trained_model.clear()
    st.rerun()

try:
    model, metadata = load_trained_model(str(MODEL_PATH), str(METADATA_PATH))
except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.info(
        "First, run the training section in your gold training notebook once. "
        "It should create **gold_arima_model.pkl** and **model_metadata.json**. "
        "Then put those two files in the same folder as **app.py** and start "
        "the Streamlit app again. The CSV is not needed when using this app."
    )
    st.stop()

order = metadata.get("order", "Not available")
if isinstance(order, (list, tuple)):
    order_text = f"ARIMA{tuple(order)}"
else:
    order_text = str(order)

info1, info2, info3 = st.columns(3)
info1.metric("Loaded model", order_text)
info2.metric("Training observations", str(metadata.get("observations", "Not recorded")))
info3.metric("Last training month", str(metadata.get("last_date", "Not recorded")))

st.success("Trained model loaded successfully. No dataset upload is required.")
st.subheader("Future Gold Price Forecast")
forecast_months = st.slider(
    "How many months should the model forecast?",
    min_value=1,
    max_value=36,
    value=12,
    step=1,
)

try:
    prediction_df = create_forecast(model, metadata, forecast_months)
except Exception as error:
    st.error(f"Prediction could not be generated: {error}")
    st.stop()

first_prediction = float(prediction_df.iloc[0]["Predicted Price"])
last_prediction = float(prediction_df.iloc[-1]["Predicted Price"])
metric1, metric2 = st.columns(2)
metric1.metric("First forecasted month", prediction_df.iloc[0]["Month"], f"{first_prediction:,.2f}")
metric2.metric("Last forecasted month", prediction_df.iloc[-1]["Month"], f"{last_prediction:,.2f}")

st.markdown("**Forecast chart**")
chart_data = prediction_df.set_index("Month")
st.line_chart(chart_data)

st.markdown("**Forecast values and 95% confidence interval**")
st.dataframe(
    prediction_df.style.format(
        {
            "Predicted Price": "{:,.2f}",
            "Lower 95% CI": "{:,.2f}",
            "Upper 95% CI": "{:,.2f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)

csv_data = prediction_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download forecast as CSV",
    data=csv_data,
    file_name="gold_predictions.csv",
    mime="text/csv",
)

st.caption(
    "Note: These are statistical model estimates, not guaranteed future prices. "
    "Price units are the same as those used in the training dataset."
)
