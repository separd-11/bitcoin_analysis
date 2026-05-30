import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from pycaret.regression import setup, compare_models, pull, predict_model

# Set page configuration
st.set_page_config(page_title="BTC Analytics", layout="wide")
st.title("Bitcoin Price Analysis & Prediction Pipeline")

# --- SIDEBAR NAVIGATION ---
st.sidebar.header("Navigation")
menu = st.sidebar.radio(
    "Select Analysis Phase:",
    ["1. Descriptive (What happened?)", 
     "2. Diagnostic (Why did it happen?)", 
     "3. Predictive (What will happen?)", 
     "4. Prescriptive (What should we do?)"]
)

# --- DATA LOADING ---
@st.cache_data
def load_data():
    # Fetch 2 years of daily Bitcoin data
    btc = yf.Ticker("BTC-USD")
    df = btc.history(period="2y")
    df.reset_index(inplace=True)
    
    # Feature Engineering
    df['MA_7'] = df['Close'].rolling(window=7).mean()
    df['MA_30'] = df['Close'].rolling(window=30).mean()
    df['Daily_Return'] = df['Close'].pct_change() * 100
    
    # Create Target Variable (Predicting TOMORROW'S close price)
    df['Target_Next_Close'] = df['Close'].shift(-1)
    
    # Drop rows with NaN values
    df.dropna(inplace=True)
    return df

df = load_data()

# --- 1. DESCRIPTIVE ANALYTICS ---
if menu == "1. Descriptive (What happened?)":
    st.header("Descriptive Analytics")
    st.write("This section summarizes the historical Bitcoin data, highlighting essential characteristics like central tendency and dispersion.")
    
    st.subheader("Raw Data Preview")
    st.dataframe(df.tail())
    
    # Calculate measures of central tendency and dispersion
    mean_price = df['Close'].mean()
    median_price = df['Close'].median()
    std_price = df['Close'].std()
    
    st.subheader("Key Statistical Measures")
    col1, col2, col3 = st.columns(3)
    col1.metric("Mean Price", f"${mean_price:,.2f}")
    col2.metric("Median Price", f"${median_price:,.2f}")
    col3.metric("Standard Deviation", f"${std_price:,.2f}")
    
    st.subheader("Bitcoin Closing Price History")
    fig = px.line(df, x='Date', y='Close', title="BTC-USD Closing Price (Last 2 Years)")
    st.plotly_chart(fig, width='stretch')

# --- 2. DIAGNOSTIC ANALYTICS ---
elif menu == "2. Diagnostic (Why did it happen?)":
    st.header("Diagnostic Analytics")
    st.write("Investigating the data to determine relationships between variables, market regimes, and extreme anomalies.")
    
    # Part A: Correlation
    st.subheader("1. Correlation Analysis")
    corr_cols = ['Close', 'Volume', 'MA_7', 'MA_30', 'Daily_Return']
    corr_matrix = df[corr_cols].corr()
    
    fig_corr = px.imshow(corr_matrix, text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
    st.plotly_chart(fig_corr, width='stretch')

    # Part B: Clustering (Unsupervised Learning)
    st.markdown("---")
    st.subheader("2. Market Regime Clustering (Unsupervised Learning)")
    
    cluster_features = ['Daily_Return', 'Volume']
    cluster_data = df[cluster_features].copy()
    
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(cluster_data)
    
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    cluster_data['Cluster'] = kmeans.fit_predict(scaled_data)
    
    cluster_mapping = {0: "Regime A (Normal/Sideways)", 1: "Regime B (High Volatility)", 2: "Regime C (Volume Spikes)"}
    cluster_data['Market Regime'] = cluster_data['Cluster'].map(cluster_mapping)
    
    fig_cluster = px.scatter(
        cluster_data, x='Daily_Return', y='Volume', color='Market Regime',
        title="Bitcoin Market Regimes Discovered via K-Means", opacity=0.7
    )
    st.plotly_chart(fig_cluster, width='stretch')
    
    # Part C: Anomaly Detection (Isolation Forest)
    st.markdown("---")
    st.subheader("3. Anomaly Detection (Isolation Forest)")
    st.write("Using an Isolation Forest algorithm to mathematically detect extreme, abnormal trading days (top 5% anomalies).")
    
    # Train Isolation Forest
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    df['Anomaly'] = iso_forest.fit_predict(scaled_data) # -1 is anomaly, 1 is normal
    df['Anomaly_Label'] = df['Anomaly'].map({1: 'Normal', -1: 'Anomaly'})
    
    fig_anom = px.scatter(
        df, x='Date', y='Close', color='Anomaly_Label',
        color_discrete_map={'Normal': '#1f77b4', 'Anomaly': 'red'},
        title="Detected Anomalies in BTC Price History"
    )
    st.plotly_chart(fig_anom, width='stretch')
    st.error("**Diagnostic Insight:** The red dots represent days where the combination of volatility and trading volume was highly unusual, often corresponding to major market crashes or sudden bullish breakouts.")

# --- 3. PREDICTIVE ANALYTICS ---
elif menu == "3. Predictive (What will happen?)":
    st.header("Predictive Analytics (AutoML with PyCaret)")
    st.write("Using PyCaret to automatically train, evaluate, and compare multiple machine learning models to predict the next day's closing price.")
    
    features_and_target = ['Close', 'Volume', 'MA_7', 'MA_30', 'Target_Next_Close']
    pycaret_df = df[features_and_target].copy()
    
    st.subheader("🚀 PyCaret AutoML Leaderboard")
    
    @st.cache_resource
    def run_pycaret(data):
        reg_setup = setup(data=data, target='Target_Next_Close', session_id=42, verbose=False, use_gpu=False)
        best = compare_models(exclude=['lightgbm', 'xgboost'], sort='R2', verbose=False)
        leaderboard = pull()
        return best, leaderboard

    with st.spinner("Running PyCaret AutoML... This might take a minute or two on the first run!"):
        best_model, leaderboard_df = run_pycaret(pycaret_df)
    
    st.dataframe(leaderboard_df.style.highlight_max(subset=['R2'], color='lightgreen'))
    st.success(f"**Winning Model Selected by PyCaret:** `{best_model}`")
    
    st.subheader("Actual vs. Predicted Prices")
    predictions_df = predict_model(best_model, data=pycaret_df)
    
    fig_pred = go.Figure()
    fig_pred.add_trace(go.Scatter(x=df['Date'], y=predictions_df['Target_Next_Close'], mode='lines', name='Actual Price'))
    fig_pred.add_trace(go.Scatter(x=df['Date'], y=predictions_df['prediction_label'], mode='lines', name='Predicted Price', line=dict(dash='dot')))
    fig_pred.update_layout(title="Predictions using PyCaret's Best Model", xaxis_title="Date", yaxis_title="Price (USD)")
    
    st.plotly_chart(fig_pred, width='stretch')

# --- 4. PRESCRIPTIVE ANALYTICS ---
elif menu == "4. Prescriptive (What should we do?)":
    st.header("Prescriptive Analytics")
    st.write("Combining our Predictive model with live Alternative Data (Fear & Greed Index) to generate actionable recommendations.")
    
    # 1. Prediction Logic
    last_row = df.iloc[-1:]
    current_price = last_row['Close'].values[0]
    
    features_and_target = ['Close', 'Volume', 'MA_7', 'MA_30', 'Target_Next_Close']
    pycaret_df = df[features_and_target].copy()
    
    @st.cache_resource
    def get_prescriptive_model(data):
        setup(data=data, target='Target_Next_Close', session_id=42, verbose=False, use_gpu=False)
        return compare_models(exclude=['lightgbm', 'xgboost'], sort='R2', n_select=1, verbose=False)
    
    best_model = get_prescriptive_model(pycaret_df)
    prediction = predict_model(best_model, data=last_row)
    predicted_tomorrow = prediction['prediction_label'].values[0]
    
    percent_change = ((predicted_tomorrow - current_price) / current_price) * 100
    
    # 2. Fetch Live Fear & Greed Index
    try:
        fng_response = requests.get("https://api.alternative.me/fng/?limit=1").json()
        fng_value = int(fng_response['data'][0]['value'])
        fng_classification = fng_response['data'][0]['value_classification']
    except:
        fng_value = 50
        fng_classification = "Neutral"

    st.subheader("Actionable Intelligence")
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Close Price", f"${current_price:,.2f}")
    col2.metric("Predicted Next Price", f"${predicted_tomorrow:,.2f}", f"{percent_change:.2f}%")
    col3.metric("Live Market Sentiment", f"{fng_value}/100", fng_classification)
    
    # 3. Enhanced Business Logic
    st.markdown("### 🤖 Algorithmic Recommendation")
    
    volatility_threshold = df['Daily_Return'].std() / 100 
    
    if (percent_change / 100) > volatility_threshold and fng_value < 40:
        st.success("✅ **STRONG BUY** - Model predicts upward trend while the market is fearful (Undervalued).")
    elif (percent_change / 100) > volatility_threshold:
        st.info("🔼 **BUY** - Expected upward movement exceeds normal market volatility.")
    elif (percent_change / 100) < -volatility_threshold and fng_value > 75:
        st.error("🛑 **STRONG SELL** - Expected downward movement and market is extremely greedy (Overvalued).")
    elif (percent_change / 100) < -volatility_threshold:
        st.warning("🔻 **SELL** - Expected downward movement exceeds normal market volatility.")
    else:
        st.write("⚖️ **HOLD** - Market movement is within standard noise thresholds.")
        
    st.write("*(Disclaimer: This is a master's project demonstration, not real financial advice!)*")