"""
House Price Prediction - Streamlit Dashboard
============================================
Run with:  streamlit run app.py

Files this app reads (all in the same folder as app.py):
  house_price_model.pkl  -> the trained Linear Regression model   (required)
  metrics.json           -> evaluation scores                     (optional)
  cleaned_housing.csv    -> data for distribution + heatmap       (optional)
  test_predictions.csv   -> real actual vs predicted values       (optional)
The three optional files are created by running data_analysis.py.
"""

import html
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.ticker import FuncFormatter

from model_utils import (
    build_input_frame,
    format_usd,
    get_ocean_options,
    load_metrics,
    predict_price,
    validate_inputs,
)

# ---------------------------------------------------------------------------
# 1. PAGE CONFIGURATION  (must be the FIRST Streamlit command in the file)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide",
)

# ---------------------------------------------------------------------------
# 2. CONSTANTS
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "house_price_model.pkl"
METRICS_PATH = BASE_DIR / "metrics.json"
DATA_PATH = BASE_DIR / "cleaned_housing.csv"
PREDICTIONS_PATH = BASE_DIR / "test_predictions.csv"

# Colours
TEAL = "#2DD4BF"
BLUE = "#38BDF8"
CARD_BG = "#111827"
TEXT = "#E5E7EB"
MUTED = "#9CA3AF"

# Sidebar pages
PAGES = ["Dashboard", "Visualizations", "About Project"]
PAGE_ICONS = {"Dashboard": "🏠", "Visualizations": "📊", "About Project": "ℹ️"}

# Form fields. Keys must match the feature names used in training.
# Integer fields use int numbers, decimal fields use float numbers
# (Streamlit requires min/max/step/default to be the same type).
NUMERIC_FIELDS = {
    "longitude": {
        "label": "Longitude", "min": -125.0, "max": -114.0, "default": -122.23,
        "step": 0.01, "format": "%.2f",
        "help": "East-west position. California is roughly -124.4 to -114.3 (more negative = further west).",
    },
    "latitude": {
        "label": "Latitude", "min": 32.0, "max": 42.5, "default": 37.88,
        "step": 0.01, "format": "%.2f",
        "help": "North-south position. California is roughly 32.5 to 42.0.",
    },
    "housing_median_age": {
        "label": "Housing Median Age (years)", "min": 1, "max": 100, "default": 30,
        "step": 1,
        "help": "Median age of the houses in the area.",
    },
    "total_rooms": {
        "label": "Total Rooms", "min": 1, "max": 50000, "default": 2000,
        "step": 1,
        "help": "Total number of rooms across all houses in the area.",
    },
    "total_bedrooms": {
        "label": "Total Bedrooms", "min": 1, "max": 10000, "default": 400,
        "step": 1,
        "help": "Total number of bedrooms across all houses in the area. Cannot exceed total rooms.",
    },
    "population": {
        "label": "Population", "min": 1, "max": 50000, "default": 1000,
        "step": 1,
        "help": "Number of people living in the area.",
    },
    "households": {
        "label": "Households", "min": 1, "max": 10000, "default": 300,
        "step": 1,
        "help": "Number of households (groups of people living together) in the area.",
    },
    "median_income": {
        "label": "Median Income (x $10,000)", "min": 0.1, "max": 20.0, "default": 4.0,
        "step": 0.1, "format": "%.2f",
        "help": "Median household income in tens of thousands of dollars. Example: 4.0 means $40,000.",
    },
}
LEFT_FIELDS = ["longitude", "latitude", "housing_median_age"]
RIGHT_FIELDS = ["total_rooms", "total_bedrooms", "population", "households", "median_income"]

# ---------------------------------------------------------------------------
# 3. STYLING (dark dashboard CSS)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
/* Main background */
.stApp { background-color: #0E1117; color: #FFFFFF; }

/* Main content spacing */
.block-container { padding-top: 2rem; padding-bottom: 2rem; }

/* Headings */
h1, h2, h3 { color: #FFFFFF !important; }

/* Input labels */
label { color: #D1D5DB !important; }

/* Input fields */
.stNumberInput input {
    background-color: #1F2937 !important;
    color: white !important;
    border: 1px solid #374151 !important;
}

/* Select box */
.stSelectbox div[data-baseweb="select"] { background-color: #1F2937; color: white; }

/* Buttons */
.stButton > button {
    background-color: #0D9488; color: white; border: none;
    border-radius: 8px; padding: 0.6rem 1.5rem; font-weight: bold; width: 100%;
}
.stButton > button:hover { background-color: #0F766E; color: white; border: none; }
.stButton > button:disabled { background-color: #374151; color: #9CA3AF; }

/* Sidebar */
section[data-testid="stSidebar"] { background-color: #111827; }

/* KPI cards */
.kpi-card {
    background: linear-gradient(145deg, #1F2937, #111827);
    border: 1px solid #374151; border-left: 4px solid #2DD4BF;
    border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 0.5rem;
}
.kpi-label { color: #9CA3AF; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; }
.kpi-value { color: #2DD4BF; font-size: 1.7rem; font-weight: 700; margin: 0.2rem 0; }
.kpi-note  { color: #6B7280; font-size: 0.8rem; }

/* Prediction result card */
.result-card {
    background: linear-gradient(135deg, #0F766E, #0E7490);
    border-radius: 14px; padding: 1.5rem 2rem; margin-top: 1rem; text-align: center;
    box-shadow: 0 4px 20px rgba(45, 212, 191, 0.25);
}
.result-label { color: #CCFBF1; font-size: 1rem; letter-spacing: 0.05em; text-transform: uppercase; }
.result-value { color: #FFFFFF; font-size: 2.6rem; font-weight: 800; margin: 0.3rem 0; }
.result-note  { color: #CCFBF1; font-size: 0.85rem; }

/* Footer */
.footer { text-align: center; color: #6B7280; font-size: 0.85rem; padding: 1rem 0; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 4. LOADING FUNCTIONS (cached so files are read only once)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _load_model_file(path_text):
    return joblib.load(path_text)


def get_model():
    """Load the saved model. Returns (model, error_message)."""
    if not MODEL_PATH.exists():
        return None, (
            "house_price_model.pkl was not found in the project folder. "
            "Run `python data_analysis.py` to train and save the model."
        )
    try:
        model = _load_model_file(str(MODEL_PATH))
    except Exception as exc:  # e.g. scikit-learn version mismatch
        return None, (
            f"The model file could not be loaded ({exc}). "
            "This usually means scikit-learn here is a different version from the one "
            "used for training. Re-run data_analysis.py in this environment."
        )
    if not hasattr(model, "feature_names_in_"):
        return None, (
            "The model has no saved feature names. It must be trained on a pandas "
            "DataFrame (as data_analysis.py does). Please re-run data_analysis.py."
        )
    return model, None


@st.cache_data(show_spinner=False)
def load_csv(path_text):
    return pd.read_csv(path_text)


def get_optional_csv(path):
    """Return a DataFrame, or None if the file is missing/unreadable."""
    if not path.exists():
        return None
    try:
        return load_csv(str(path))
    except Exception:
        return None


def show_missing_file(filename):
    st.info(
        f"**{filename}** was not found in the project folder, so this chart cannot be "
        "drawn. Run `python data_analysis.py` once (the updated version saves it), "
        "then refresh this page."
    )


# ---------------------------------------------------------------------------
# 5. SESSION STATE (remembers inputs, last result and history)
# ---------------------------------------------------------------------------
def default_ocean(options):
    """INLAND was your original default; fall back to the first option."""
    if "INLAND" in options:
        return "INLAND"
    return options[0] if options else None


def init_state(ocean_options):
    for name, spec in NUMERIC_FIELDS.items():
        st.session_state.setdefault(f"in_{name}", spec["default"])
    st.session_state.setdefault("in_ocean_proximity", default_ocean(ocean_options))
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_prediction", None)


def reset_inputs(ocean_options):
    """Button callback: put every input back to its default."""
    for name, spec in NUMERIC_FIELDS.items():
        st.session_state[f"in_{name}"] = spec["default"]
    st.session_state["in_ocean_proximity"] = default_ocean(ocean_options)
    st.session_state["last_prediction"] = None


def clear_history():
    st.session_state["history"] = []


# ---------------------------------------------------------------------------
# 6. SMALL UI HELPERS
# ---------------------------------------------------------------------------
def kpi_card(label, value, note):
    return (
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>'
    )


def render_kpis(metrics):
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card("Algorithm", html.escape(str(metrics["algorithm"])), "Scikit-learn"),
                unsafe_allow_html=True)
    c2.markdown(kpi_card("R² Score", f"{metrics['r2']:.4f}", "Share of price variation explained"),
                unsafe_allow_html=True)
    c3.markdown(kpi_card("MAE", format_usd(metrics["mae"]), "Average absolute error"),
                unsafe_allow_html=True)
    c4.markdown(kpi_card("RMSE", format_usd(metrics["rmse"]), "Typical error, large misses count more"),
                unsafe_allow_html=True)


def render_header():
    st.markdown("""
    <h1 style='color:#2DD4BF;'>🏠 House Price Prediction</h1>
    <p style='color:#9CA3AF; font-size:17px;'>
        AI-powered California Housing Price Estimator
    </p>
    """, unsafe_allow_html=True)
    st.divider()


def render_footer():
    st.divider()
    st.markdown(
        f"<div class='footer'>© {datetime.now().year} House Price Prediction · "
        "Built with Python, Scikit-learn &amp; Streamlit · California Housing Dataset</div>",
        unsafe_allow_html=True,
    )


def render_sidebar(model_error):
    st.sidebar.title("🏠 HousePredict")
    st.sidebar.markdown("---")
    st.sidebar.subheader("Navigation")
    page = st.sidebar.radio(
        "Go to",
        PAGES,
        key="nav_page",  # unique key -> fixes StreamlitDuplicateElementId
        format_func=lambda p: f"{PAGE_ICONS[p]}  {p}",
    )
    st.sidebar.markdown("---")
    if model_error:
        st.sidebar.error("Model not loaded")
    else:
        st.sidebar.success("Model loaded")
    st.sidebar.caption("Machine Learning Project")
    st.sidebar.caption("Built with Python & Streamlit")
    return page


# ---------------------------------------------------------------------------
# 7. DASHBOARD PAGE
# ---------------------------------------------------------------------------
def number_field(name):
    """Draw one number input. Its value lives in st.session_state['in_<name>']."""
    spec = NUMERIC_FIELDS[name]
    options = {
        "label": spec["label"],
        "min_value": spec["min"],
        "max_value": spec["max"],
        "step": spec["step"],
        "help": spec["help"],
        "key": f"in_{name}",
    }
    if "format" in spec:
        options["format"] = spec["format"]
    st.number_input(**options)


def get_data_ranges():
    """Min/max of each feature in the training data (used only for warnings)."""
    data = get_optional_csv(DATA_PATH)
    if data is None:
        return None
    return {
        name: (float(data[name].min()), float(data[name].max()))
        for name in NUMERIC_FIELDS if name in data.columns
    }


def page_dashboard(model, model_error, ocean_options, metrics, metrics_source):
    render_kpis(metrics)
    st.caption(f"Metrics source: {metrics_source}")
    st.divider()

    st.header("Enter House Details")

    if model_error:
        st.error(model_error)
        return

    left, right = st.columns(2)
    with left:
        for name in LEFT_FIELDS:
            number_field(name)
        st.selectbox(
            "Ocean Proximity",
            ocean_options,
            key="in_ocean_proximity",
            help="How close the area is to the ocean or bay.",
        )
    with right:
        for name in RIGHT_FIELDS:
            number_field(name)

    # Collect current values and validate them
    values = {name: float(st.session_state[f"in_{name}"]) for name in NUMERIC_FIELDS}
    ocean = st.session_state["in_ocean_proximity"]
    errors, warnings = validate_inputs(values, get_data_ranges())
    for message in errors:
        st.error(message)
    for message in warnings:
        st.warning(message)

    st.divider()
    b1, b2 = st.columns([3, 1])
    predict_clicked = b1.button(
        "Predict House Price", key="btn_predict", disabled=bool(errors),
        help="Estimate the price using the trained model.",
    )
    b2.button(
        "Reset Inputs", key="btn_reset", on_click=reset_inputs, args=(ocean_options,),
        help="Put every input back to its default value.",
    )

    if predict_clicked:
        try:
            frame = build_input_frame(model, values, ocean)
            price = predict_price(model, frame)
            st.session_state["last_prediction"] = {"price": price, "ocean": ocean}
            st.session_state["history"].append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Longitude": values["longitude"],
                "Latitude": values["latitude"],
                "Age": int(values["housing_median_age"]),
                "Rooms": int(values["total_rooms"]),
                "Bedrooms": int(values["total_bedrooms"]),
                "Population": int(values["population"]),
                "Households": int(values["households"]),
                "Income (x$10k)": values["median_income"],
                "Ocean Proximity": ocean,
                "Predicted Price": format_usd(price),
            })
        except Exception as exc:
            st.error(f"Could not generate a prediction: {exc}")

    result = st.session_state["last_prediction"]
    if result:
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Estimated House Price</div>
                <div class="result-value">{format_usd(result['price'])}</div>
                <div class="result-note">Ocean proximity: {html.escape(result['ocean'])}
                · Linear Regression estimate</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if result["price"] <= 0:
            st.warning(
                "The model produced a zero or negative price. This can happen with "
                "Linear Regression when the inputs are unusual. Please check your values."
            )

    st.subheader("Prediction History (this session)")
    history = st.session_state["history"]
    if history:
        st.dataframe(pd.DataFrame(history[::-1]), hide_index=True)  # newest first
        st.button("Clear History", key="btn_clear_history", on_click=clear_history)
    else:
        st.caption("No predictions yet. Click **Predict House Price** to start.")


# ---------------------------------------------------------------------------
# 8. VISUALIZATIONS PAGE
# ---------------------------------------------------------------------------
def dark_figure(figsize=(8, 4.5)):
    """Create a matplotlib figure that matches the dark theme."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(CARD_BG)
    ax.set_facecolor(CARD_BG)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#374151")
    return fig, ax


def set_titles(ax, title, xlabel="", ylabel=""):
    ax.set_title(title, color=TEXT, fontsize=13, pad=12)
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)


def usd_axis(axis):
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"${x / 1000:,.0f}K"))


def show_figure(fig):
    st.pyplot(fig)
    plt.close(fig)


def chart_price_distribution(data):
    prices = data["median_house_value"]
    fig, ax = dark_figure()
    sns.histplot(prices, bins=40, kde=True, color=TEAL, edgecolor=CARD_BG, ax=ax)
    ax.axvline(prices.mean(), color="#FBBF24", linestyle="--", label=f"Mean {format_usd(prices.mean())}")
    ax.axvline(prices.median(), color=BLUE, linestyle="--", label=f"Median {format_usd(prices.median())}")
    ax.legend(facecolor=CARD_BG, edgecolor="#374151", labelcolor=TEXT)
    usd_axis(ax.xaxis)
    set_titles(ax, "House Price Distribution", "Median House Value", "Number of Districts")
    show_figure(fig)
    at_max = int((prices == prices.max()).sum())
    st.caption(
        f"{at_max:,} districts share the highest value ({format_usd(prices.max())}). "
        "The dataset limits very high prices, which creates the spike on the right."
    )


def chart_correlation(data):
    corr = data.select_dtypes(include="number").corr()
    fig, ax = dark_figure((9, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                annot_kws={"size": 8}, linewidths=0.5, linecolor=CARD_BG, ax=ax)
    ax.tick_params(colors=MUTED)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.collections[0].colorbar.ax.tick_params(colors=MUTED)
    set_titles(ax, "Feature Correlation Heatmap")
    show_figure(fig)
    st.caption("Values near +1 or -1 mean a strong relationship; values near 0 mean little relationship.")


def chart_actual_vs_predicted(preds):
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = dark_figure((6, 5))
        ax.scatter(preds["actual"], preds["predicted"], alpha=0.35, s=10, color=TEAL)
        low = min(preds["actual"].min(), preds["predicted"].min())
        high = max(preds["actual"].max(), preds["predicted"].max())
        ax.plot([low, high], [low, high], color="#FBBF24", linestyle="--", label="Perfect prediction")
        ax.legend(facecolor=CARD_BG, edgecolor="#374151", labelcolor=TEXT)
        usd_axis(ax.xaxis)
        usd_axis(ax.yaxis)
        set_titles(ax, "Actual vs Predicted", "Actual Price", "Predicted Price")
        show_figure(fig)
    with c2:
        residuals = preds["actual"] - preds["predicted"]
        fig, ax = dark_figure((6, 5))
        sns.histplot(residuals, bins=40, color=BLUE, edgecolor=CARD_BG, ax=ax)
        ax.axvline(0, color="#FBBF24", linestyle="--")
        usd_axis(ax.xaxis)
        set_titles(ax, "Prediction Errors (Actual - Predicted)", "Error", "Count")
        show_figure(fig)
    st.caption(
        f"Based on {len(preds):,} test-set rows saved by data_analysis.py. "
        "Points close to the dashed line are accurate predictions."
    )


def chart_performance(metrics, preds):
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = dark_figure((6, 4.5))
        bars = ax.bar(["MAE", "RMSE"], [metrics["mae"], metrics["rmse"]], color=[TEAL, BLUE])
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    format_usd(bar.get_height()), ha="center", va="bottom", color=TEXT)
        usd_axis(ax.yaxis)
        set_titles(ax, "Prediction Error (lower is better)", "", "US Dollars")
        show_figure(fig)
        st.write(f"**R² Score: {metrics['r2']:.4f}**  — the model explains about "
                 f"{metrics['r2'] * 100:.1f}% of the variation in house prices.")
        st.progress(min(max(float(metrics["r2"]), 0.0), 1.0))
    with c2:
        if preds is None:
            show_missing_file("test_predictions.csv")
        else:
            bands = pd.qcut(preds["actual"], 5, duplicates="drop")
            abs_error = (preds["actual"] - preds["predicted"]).abs()
            by_band = abs_error.groupby(bands, observed=True).mean()
            labels = [f"${iv.left / 1000:,.0f}K–${iv.right / 1000:,.0f}K" for iv in by_band.index]
            fig, ax = dark_figure((6, 4.5))
            ax.bar(labels, by_band.values, color=TEAL)
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            usd_axis(ax.yaxis)
            set_titles(ax, "Average Error by Actual Price Range", "", "Mean Absolute Error")
            show_figure(fig)
            st.caption("Shows whether the model is more accurate for cheaper or more expensive areas.")


def page_visualizations(model, metrics):
    st.header("Data & Model Visualizations")
    data = get_optional_csv(DATA_PATH)
    preds = get_optional_csv(PREDICTIONS_PATH)
    if preds is not None and not {"actual", "predicted"} <= set(preds.columns):
        preds = None

    tab1, tab2, tab3, tab4 = st.tabs([
        "Price Distribution", "Correlation Heatmap", "Actual vs Predicted", "Model Performance",
    ])
    with tab1:
        if data is None or "median_house_value" not in data.columns:
            show_missing_file("cleaned_housing.csv")
        else:
            chart_price_distribution(data)
    with tab2:
        if data is None:
            show_missing_file("cleaned_housing.csv")
        else:
            chart_correlation(data)
    with tab3:
        if preds is None:
            show_missing_file("test_predictions.csv")
        else:
            chart_actual_vs_predicted(preds)
    with tab4:
        chart_performance(metrics, preds)


# ---------------------------------------------------------------------------
# 9. ABOUT PAGE
# ---------------------------------------------------------------------------
def page_about(metrics):
    st.header("About This Project")

    st.subheader("Introduction")
    st.write(
        "This project is a machine learning web application that estimates the median "
        "house value of an area in California from its location, housing and "
        "population details."
    )

    st.subheader("Problem Statement")
    st.write(
        "House prices depend on many factors at once, such as location, income level and "
        "population. Guessing a fair price by hand is difficult, so we need a "
        "data-driven way to estimate it."
    )

    st.subheader("Objective")
    st.write(
        "Build and evaluate a regression model that predicts median house value, and "
        "make it easy to use through an interactive dashboard."
    )

    st.subheader("Dataset")
    data = get_optional_csv(DATA_PATH)
    size_text = f" It contains {len(data):,} rows." if data is not None else ""
    st.write(
        "**California Housing Prices** (Kaggle, by camnugent): each row describes one "
        "census area (district) in California." + size_text
    )
    st.markdown(
        "- **Inputs:** longitude, latitude, housing median age, total rooms, total bedrooms, "
        "population, households, median income, ocean proximity\n"
        "- **Target (what we predict):** median house value"
    )

    st.subheader("Machine Learning Algorithm")
    st.write(
        "**Linear Regression** learns a straight-line (weighted sum) relationship between "
        "the input features and the house price. It is simple, fast and easy to explain, "
        "which makes it a good baseline model."
    )

    st.subheader("Technologies Used")
    st.markdown(
        "- **Python** – programming language\n"
        "- **Pandas & NumPy** – data handling\n"
        "- **Matplotlib & Seaborn** – charts\n"
        "- **Scikit-learn** – Linear Regression and evaluation metrics\n"
        "- **Streamlit** – web application\n"
        "- **Joblib** – saving and loading the trained model"
    )

    st.subheader("Evaluation Metrics")
    st.table(pd.DataFrame({
        "Metric": ["MAE", "MSE", "RMSE", "R² Score"],
        "Value": [format_usd(metrics["mae"]), f"{metrics['mse']:,.2f}",
                  format_usd(metrics["rmse"]), f"{metrics['r2']:.4f}"],
        "Meaning": [
            "Average size of the prediction error",
            "Average of squared errors (punishes big mistakes)",
            "Square root of MSE, in dollars",
            "Share of price variation the model explains (1.0 is perfect)",
        ],
    }))

    st.subheader("Project Workflow")
    st.markdown(
        "1. Download the California Housing dataset\n"
        "2. Explore the data (EDA) and create visualizations\n"
        "3. Clean the data (fill missing `total_bedrooms` with the median)\n"
        "4. One-hot encode `ocean_proximity`\n"
        "5. Split into 80% training and 20% testing data\n"
        "6. Train the Linear Regression model\n"
        "7. Evaluate with MAE, MSE, RMSE and R²\n"
        "8. Save the model and build this Streamlit dashboard"
    )


# ---------------------------------------------------------------------------
# 10. MAIN
# ---------------------------------------------------------------------------
def main():
    model, model_error = get_model()
    ocean_options = get_ocean_options(model) if model is not None else []
    init_state(ocean_options)
    metrics, metrics_source = load_metrics(METRICS_PATH)

    page = render_sidebar(model_error)
    render_header()

    if page == "Dashboard":
        page_dashboard(model, model_error, ocean_options, metrics, metrics_source)
    elif page == "Visualizations":
        page_visualizations(model, metrics)
    else:
        page_about(metrics)

    render_footer()


main()
