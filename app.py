import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime

# =====================================================================
# 1. BACKEND CORE ENGINE (Object-Oriented Logic Layer)
# =====================================================================
class FinancialEngine:
    """
    The master engine class that houses all core multi-asset data fetching,
    portfolio tracking math, and stochastic forecasting loops.
    """
    @staticmethod
    def fetch_portfolio_data(tickers, start, end):
        """
        Fetches adjusted closing prices, automatically checking for pre-IPO 
        dates and shifting the timeline forward dynamically if needed.
        """
        try:
            data = yf.download(tickers, start=start, end=end, progress=False)
            if data.empty:
                return None, "No market data found for the given tickers and date range."
            
            # Flatten multi-index columns if they exist (common with multiple tickers)
            if isinstance(data.columns, pd.MultiIndex):
                close_type = "Adj Close" if "Adj Close" in data.columns.levels[0] else "Close"
                data = data[close_type]
            else:
                close_col = "Adj Close" if "Adj Close" in data.columns else "Close"
                data = data[[close_col]]
                data.columns = tickers
                
            # Pre-IPO Check & Self-Healing Timeline Adjustment
            adjusted_start = None
            log_messages = []
            
            for ticker in tickers:
                first_valid_idx = data[ticker].first_valid_index()
                
                if first_valid_idx is None:
                    return None, f"Asset '{ticker}' has no data available in this range."
                
                if first_valid_idx > pd.to_datetime(start):
                    log_messages.append(f"{ticker} went public late. Truncating start to {first_valid_idx.strftime('%Y-%m-%d')}.")
                    if adjusted_start is None or first_valid_idx > adjusted_start:
                        adjusted_start = first_valid_idx
                        
            if adjusted_start is not None:
                data = data.loc[adjusted_start:]
                status_msg = "\n".join(log_messages)
            else:
                status_msg = "Historical data successfully downloaded and aligned."
                
            data = data.dropna()
            if data.empty:
                return None, "No overlapping active timeline found for your combination of tickers."
            return data, status_msg
        except Exception as e:
            return None, f"Network or Data Error: {str(e)}"

    @staticmethod
    def run_portfolio_monte_carlo(final_value, daily_returns, weights, future_days=504, num_simulations=100):
        """
        Executes stochastic forecasting using Weighted Geometric Brownian Motion 
        combined with unexpected random macroeconomic shock scenarios.
        """
        portfolio_historical_returns = daily_returns.dot(weights)
        mean_return = portfolio_historical_returns.mean()
        volatility = portfolio_historical_returns.std()
        simulation_results = np.zeros((future_days, num_simulations))
        simulation_results[0, :] = final_value
        shock_chance = 0.01 
        
        for t in range(1, future_days):
            random_shocks = np.random.normal(0, 1, num_simulations)
            drift = mean_return - (0.5 * (volatility**2))
            diffusion = volatility * random_shocks
            
            macro_shocks = np.zeros(num_simulations)
            for sim in range(num_simulations):
                if np.random.rand() < shock_chance:
                    # 70% chance of a market crash (-5% to -15%), 30% chance of a market surge (+5% to +10%)
                    if np.random.rand() < 0.70:
                        macro_shocks[sim] = np.random.uniform(-0.15, -0.05)
                    else:
                        macro_shocks[sim] = np.random.uniform(0.05, 0.10)
            simulation_results[t] = simulation_results[t - 1] * np.exp(drift + diffusion) * (1 + macro_shocks)
        return simulation_results

# =====================================================================
# 2. FRONTEND USER INTERFACE (Streamlit Web Presentation Layer)
# =====================================================================
st.set_page_config(page_title="OCR NEA: Multi-Asset Investment Suite", layout="wide")
st.title("OCR NEA: Multi-Asset Investment Suite")

# Left Panel (Configuration Parameters in Sidebar)
st.sidebar.header("Configuration Parameters")
ticker_input = st.sidebar.text_input("Stock Tickers (comma separated):", value="AAPL, TSLA, SPY")
weights_input = st.sidebar.text_input("Allocation Weights % (comma separated):", value="40, 30, 30")
capital_input = st.sidebar.text_input("Initial Capital (£):", value="5000")
start_date = st.sidebar.text_input("Start Date (YYYY-MM-DD):", value="2020-01-01")
end_date = st.sidebar.text_input("End Date (YYYY-MM-DD):", value="2025-01-01")

run_btn = st.sidebar.button("Run Analysis Engine", type="primary", use_container_width=True)

# Activity Terminal Logging Box Placeholder in Sidebar
st.sidebar.subheader("System Log Output:")
log_box = st.sidebar.empty()
logs = ["System ready. Input metrics and click Run."]
log_box.code("\n\n".join(logs), language=None)

def log_terminal(message):
    logs.append(message)
    log_box.code("\n\n".join(logs), language=None)

# Right Panel (Visual Display)
if run_btn:
    # 1. Parse Window Input Fields
    raw_tickers = ticker_input.split(",")
    tickers = [t.upper().strip() for t in raw_tickers if t.strip()]
    raw_weights = weights_input.split(",")

    # Validation checks
    if not tickers:
        st.error("**Input Validation Error:** You must enter at least one valid ticker symbol.")
        st.stop()

    try:
        weights = [float(w.strip()) / 100.0 for w in raw_weights if w.strip()]
        if len(weights) != len(tickers):
            st.error(f"**Allocation Mismatch:** You entered {len(tickers)} tickers but {len(weights)} weights.")
            st.stop()
        if not np.isclose(sum(weights), 1.0):
            st.error(f"**Weight Error:** Your portfolio total equals {sum(weights)*100:.1f}%. It must add up to exactly 100%.")
            st.stop()
        weight_vector = np.array(weights)
    except ValueError:
        st.error("**Input Error:** Weights must contain numbers only, separated by commas.")
        st.stop()

    try:
        initial_money = float(capital_input)
        if initial_money <= 0:
            raise ValueError
    except ValueError:
        st.error("**Input Error:** Initial Capital must be a positive number.")
        st.stop()

    start_str = start_date.strip()
    end_str = end_date.strip()
    try:
        if datetime.strptime(start_str, "%Y-%m-%d") >= datetime.strptime(end_str, "%Y-%m-%d"):
            st.error("**Timeline Error:** Start Date must fall chronologically before the End Date.")
            st.stop()
    except ValueError:
        st.error("**Format Error:** Dates must conform strictly to YYYY-MM-DD formatting.")
        st.stop()

    # 2. Link directly to Background Engineering Logic via Parameters
    log_terminal(f"Initiating remote query stream for: {tickers}...")
    with st.spinner("Downloading market data and executing Monte Carlo simulations..."):
        historical_data, log_info = FinancialEngine.fetch_portfolio_data(tickers, start_str, end_str)
    log_terminal(log_info)

    if historical_data is None:
        st.error(f"**Processing Abandoned:** {log_info}")
        st.stop()

    # 3. Process historical configurations
    normalized_prices = historical_data / historical_data.iloc[0]
    portfolio_series = normalized_prices.dot(weight_vector) * initial_money
    final_historical_value = portfolio_series.iloc[-1]

    log_terminal(f"📈 Backtest Completed:\nValue on Cut-off: £{final_historical_value:,.2f}")

    # 4. Trigger Advanced Forecast calculations
    daily_asset_returns = historical_data.pct_change().dropna()
    future_trading_days = 504
    num_sims = 100
    sim_paths = FinancialEngine.run_portfolio_monte_carlo(
        final_value=final_historical_value,
        daily_returns=daily_asset_returns,
        weights=weight_vector,
        future_days=future_trading_days,
        num_simulations=num_sims
    )

    # 5. Extract Stochastic Interval Zones
    p5_worst = np.percentile(sim_paths, 5, axis=1)
    p50_median = np.percentile(sim_paths, 50, axis=1)
    p95_best = np.percentile(sim_paths, 95, axis=1)

    # Top Summary Metrics Row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cut-off Historical Value", f"£{final_historical_value:,.2f}")
    m2.metric("95th Percentile (Optimistic)", f"£{p95_best[-1]:,.2f}")
    m3.metric("50th Percentile (Median)", f"£{p50_median[-1]:,.2f}")
    m4.metric("5th Percentile (Tail Risk)", f"£{p5_worst[-1]:,.2f}")

    # 6. Build Matplotlib figure with exact original styling
    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Plot Portfolio Past
    ax.plot(portfolio_series.values, label="Historical Past Track", color="darkblue", lw=2)

    # Align timelines and sketch individual paths
    time_axis_future = np.arange(len(portfolio_series), len(portfolio_series) + future_trading_days)
    for sim in range(sim_paths.shape[1]):
        ax.plot(time_axis_future, sim_paths[:, sim], alpha=0.08, lw=0.8, color="grey")

    # Plot interval spreads
    ax.plot(time_axis_future, p95_best, label="95th Percentile (Optimistic)", color="green", linestyle=":", lw=2)
    ax.plot(time_axis_future, p50_median, label="50th Percentile (Median Expected)", color="orange", lw=2)
    ax.plot(time_axis_future, p5_worst, label="5th Percentile (Pessimistic Risk)", color="crimson", linestyle=":", lw=2)

    ax.fill_between(time_axis_future, p5_worst, p95_best, color="orange", alpha=0.08, label="90% Confidence Spread")
    ax.axvline(x=len(portfolio_series), color="black", linestyle="--", alpha=0.7, label="Cut-off timeline")

    # Final canvas dressing
    ticker_weight_labels = ", ".join([f"{t}({w*100:.0f}%)" for t, w in zip(tickers, weight_vector)])
    ax.set_title(f"Portfolio Simulation Suite [{ticker_weight_labels}]", fontsize=11, fontweight="bold")
    ax.set_xlabel("Cumulative Trading Days Timeline")
    ax.set_ylabel("Portfolio Value Valuation (£)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    st.pyplot(fig)
    log_terminal("Simulation workspace render updated successfully.")

else:
    # Blank initial state matching original UI
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.text(0.5, 0.5, "Awaiting Data   6 Calculation Sequence...", ha="center", va="center", fontsize=12, color="gray")
    ax.set_xticks([])
    ax.set_yticks([])
    st.pyplot(fig)


