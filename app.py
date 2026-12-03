import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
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
                close_type = "Adj Close" if "Adj Close" in data.columns.levels else "Close"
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
                    log_messages.append(f"⚠️ {ticker} went public late. Truncating start to {first_valid_idx.strftime('%Y-%m-%d')}.")
                    if adjusted_start is None or first_valid_idx > adjusted_start:
                        adjusted_start = first_valid_idx
                        
            if adjusted_start is not None:
                data = data.loc[adjusted_start:]
                status_msg = "\n".join(log_messages)
            else:
                status_msg = "✅ Historical data successfully downloaded and aligned."
                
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
# 2. FRONTEND USER INTERFACE (Event-Driven Presentation Layer)
# =====================================================================
class PortfolioApp:
    """
    Handles user interaction windows, input configurations, error alerts,
    and dynamically binds backend execution to integrated canvas objects.
    """
    def __init__(self, root):
        self.root = root
        self.root.title("OCR NEA: Multi-Asset Investment Suite")
        self.root.geometry("1200x750")
        self.root.minsize(1000, 600)
        
        # Configure layout frame components
        self.setup_layout_frames()
        self.build_input_controls()
        self.initialize_blank_chart()

    def setup_layout_frames(self):
        """Creates left pane for user variables and right pane for graph output."""
        # Left Panel (Inputs)
        self.left_frame = ttk.LabelFrame(self.root, text=" Configuration Parameters ", padding=15)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        # Right Panel (Visual Display)
        self.right_frame = ttk.Frame(self.root, padding=10)
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    def build_input_controls(self):
        """Assembles interactive labels, text elements, and calculation triggers."""
        # Tickers input row
        ttk.Label(self.left_frame, text="Stock Tickers (comma separated):").pack(anchor=tk.W, pady=(5,0))
        self.ticker_entry = ttk.Entry(self.left_frame, width=35)
        self.ticker_entry.insert(0, "AAPL, TSLA, SPY")
        self.ticker_entry.pack(anchor=tk.W, pady=(0,10))
        
        # Weights allocation row
        ttk.Label(self.left_frame, text="Allocation Weights % (comma separated):").pack(anchor=tk.W, pady=(5,0))
        self.weights_entry = ttk.Entry(self.left_frame, width=35)
        self.weights_entry.insert(0, "40, 30, 30")
        self.weights_entry.pack(anchor=tk.W, pady=(0,10))
        
        # Investment Principal row
        ttk.Label(self.left_frame, text="Initial Capital (£):").pack(anchor=tk.W, pady=(5,0))
        self.capital_entry = ttk.Entry(self.left_frame, width=35)
        self.capital_entry.insert(0, "5000")
        self.capital_entry.pack(anchor=tk.W, pady=(0,10))
        
        # Timeline boundaries rows
        ttk.Label(self.left_frame, text="Start Date (YYYY-MM-DD):").pack(anchor=tk.W, pady=(5,0))
        self.start_entry = ttk.Entry(self.left_frame, width=35)
        self.start_entry.insert(0, "2020-01-01")
        self.start_entry.pack(anchor=tk.W, pady=(0,10))
        
        ttk.Label(self.left_frame, text="End Date (YYYY-MM-DD):").pack(anchor=tk.W, pady=(5,0))
        self.end_entry = ttk.Entry(self.left_frame, width=35)
        self.end_entry.insert(0, "2025-01-01")
        self.end_entry.pack(anchor=tk.W, pady=(0,15))
        
        # Calculation Activation Button
        self.run_btn = ttk.Button(self.left_frame, text="⚡ Run Analysis Engine", command=self.execute_processing_pipeline)
        self.run_btn.pack(fill=tk.X, pady=10)
        
        # Activity Terminal Logging Box inside the UI
        ttk.Label(self.left_frame, text="System Log Output:").pack(anchor=tk.W, pady=(15,0))
        self.log_text = tk.Text(self.left_frame, width=32, height=12, wrap=tk.WORD, font=("Courier", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_terminal("System ready. Input metrics and click Run.")

    def initialize_blank_chart(self):
        """Pre-allocates the integrated canvas framework inside the right layout panel."""
        self.fig, self.ax = plt.subplots(figsize=(8, 5))
        self.ax.text(0.5, 0.5, "Awaiting Data Calculation Sequence...", ha='center', va='center', fontsize=12, color='gray')
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def log_terminal(self, message):
        """Safely updates inner logging dashboard status display clear of main prompt block."""
        self.log_text.insert(tk.END, message + "\n\n")
        self.log_text.see(tk.END)

    def execute_processing_pipeline(self):
        """The critical linking function connecting user window input fields directly to calculations."""
        # 1. Parse Window Input Fields
        raw_tickers = self.ticker_entry.get().split(",")
        tickers = [t.upper().strip() for t in raw_tickers if t.strip()]
        
        raw_weights = self.weights_entry.get().split(",")
        
        # Validation checks
        if not tickers:
            messagebox.showerror("Input Validation Error", "You must enter at least one valid ticker symbol.")
            return
        
        try:
            weights = [float(w.strip()) / 100.0 for w in raw_weights if w.strip()]
            if len(weights) != len(tickers):
                messagebox.showerror("Allocation Mismatch", f"You entered {len(tickers)} tickers but {len(weights)} weights.")
                return
            if not np.isclose(sum(weights), 1.0):
                messagebox.showerror("Weight Error", f"Your portfolio total equals {sum(weights)*100:.1f}%. It must add up to exactly 100%.")
                return
            weight_vector = np.array(weights)
        except ValueError:
            messagebox.showerror("Input Error", "Weights must contain numbers only, separated by commas.")
            return

        try:
            initial_money = float(self.capital_entry.get())
            if initial_money <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Input Error", "Initial Capital must be a positive number.")
            return

        start_date = self.start_entry.get().strip()
        end_date = self.end_entry.get().strip()
        try:
            if datetime.strptime(start_date, "%Y-%m-%d") >= datetime.strptime(end_date, "%Y-%m-%d"):
                messagebox.showerror("Timeline Error", "Start Date must fall chronologically before the End Date.")
                return
        except ValueError:
            messagebox.showerror("Format Error", "Dates must conform strictly to YYYY-MM-DD formatting.")
            return

        # 2. Link directly to Background Engineering Logic via Parameters
        self.log_terminal(f"Initiating remote query stream for: {tickers}...")
        historical_data, log_info = FinancialEngine.fetch_portfolio_data(tickers, start_date, end_date)
        self.log_terminal(log_info)

        if historical_data is None:
            messagebox.showerror("Processing Abandoned", log_info)
            return

        # 3. Process historical configurations
        normalized_prices = historical_data / historical_data.iloc[0]
        portfolio_series = normalized_prices.dot(weight_vector) * initial_money
        final_historical_value = portfolio_series.iloc[-1]

        self.log_terminal(f"📈 Backtest Completed:\nValue on Cut-off: £{final_historical_value:,.2f}")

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

        # 6. Repaint embedded UI Matplotlib canvas with generated trends
        self.ax.clear()
        
        # Plot Portfolio Past
        self.ax.plot(portfolio_series.values, label="Historical Past Track", color="darkblue", lw=2)
        
        # Align timelines and sketch individual paths
        time_axis_future = np.arange(len(portfolio_series), len(portfolio_series) + future_trading_days)
        for sim in range(sim_paths.shape[1]):
            self.ax.plot(time_axis_future, sim_paths[:, sim], alpha=0.08, lw=0.8, color="grey")

        # Plot interval spreads
        self.ax.plot(time_axis_future, p95_best, label="95th Percentile (Optimistic)", color="green", linestyle=":", lw=2)
        self.ax.plot(time_axis_future, p50_median, label="50th Percentile (Median Expected)", color="orange", lw=2)
        self.ax.plot(time_axis_future, p5_worst, label="5th Percentile (Pessimistic Risk)", color="crimson", linestyle=":", lw=2)
        
        self.ax.fill_between(time_axis_future, p5_worst, p95_best, color="orange", alpha=0.08, label="90% Confidence Spread")
        self.ax.axvline(x=len(portfolio_series), color="black", linestyle="--", alpha=0.7, label="Cut-off timeline")
        
        # Final canvas dressing
        ticker_weight_labels = ", ".join([f"{t}({w*100:.0f}%)" for t, w in zip(tickers, weight_vector)])
        self.ax.set_title(f"Portfolio Simulation Suite [{ticker_weight_labels}]", fontsize=10, fontweight="bold")
        self.ax.set_xlabel("Cumulative Trading Days Timeline")
        self.ax.set_ylabel("Portfolio Value Valuation (£)")
        self.ax.legend(loc="upper left", fontsize=8)
        self.ax.grid(True, alpha=0.2)
        
        # Flush the buffer updates onto user layout panel
        self.fig.tight_layout()
        self.canvas.draw()
        self.log_terminal("Simulation workspace render updated successfully.")

# =====================================================================
# 3. SYSTEM APPLICATION ENTRY POINT (Main Loop Activation)
# =====================================================================
if __name__ == "__main__":
    # Create the root system window and pass it to our tracking framework
    root_window = tk.Tk()
    app = PortfolioApp(root_window)
    # Engage event processing mainloop tracking system interactions
    root_window.mainloop()
