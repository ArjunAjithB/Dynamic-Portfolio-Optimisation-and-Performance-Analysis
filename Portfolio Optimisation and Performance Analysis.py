import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize

# 1. User Inputs
risk_free_rate = float(input("Enter your custom risk-free rate (in decimal, e.g., 0.03 for 3%): "))
investment_amount = float(input("Enter the total investment amount: "))

#2. Stocks Data Collection
stocks = ["TCS.NS", "BAJFINANCE.NS", "RELIANCE.NS", "EICHERMOT.NS" ,"ASIANPAINT.NS", "HINDUNILVR.NS", "DIVISLAB.NS", "DLF.NS", "LT.NS", "TATAELXSI.NS"]
 # Modify as needed
benchmark = "^NSEI"  # NIFTY 50 as market benchmark
data = yf.download(stocks + [benchmark], start="2005-01-01", end="2025-01-01", auto_adjust=True)
current_prices = yf.download(stocks, period="1d", auto_adjust=True)["Close"].iloc[-1].to_dict() #Flatten the Dictionary

#3. Computations
#Daily Returns
returns = data["Close"].pct_change(fill_method=None).dropna()
market_returns = returns[benchmark]
del returns[benchmark]
#Mean Returns and Covariance Matrix
mean_returns = returns.mean()*252
cov_matrix = returns.cov()*252
#4.1 Portfolio Simulation with Random Weights
num_portfolios = 10000
returns_list, risk_list, sharpe_list, weights_list = [], [], [], []
results = []

for i in range(num_portfolios):
    weights = np.random.random(len(returns.columns))
    weights /= np.sum(weights)

    port_return = np.dot(weights, mean_returns)
    port_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe_ratio = (port_return - risk_free_rate) / port_volatility

    returns_list.append(port_return)
    risk_list.append(port_volatility)
    sharpe_list.append(sharpe_ratio)
    weights_list.append(weights)
    risk_list.append(port_volatility)
    sharpe_list.append(sharpe_ratio)


    portfolio_data = {
        'Return': port_return,
        'Volatility': port_volatility,
        'Sharpe Ratio': sharpe_ratio,
        'Weights': weights
    }
    results.append(portfolio_data)

    if i == 124:
        random_portfolio_1 = portfolio_data
    if i == 459:
        random_portfolio_2 = portfolio_data

# Convert results to DataFrame
results_df = pd.DataFrame(results)
# Find MVP and MSRP
mvp = results_df.loc[results_df['Volatility'].idxmin()]
msrp = results_df.loc[results_df['Sharpe Ratio'].idxmax()]
#5. Minimum Variance and Maximum Sharpe Portfolios
min_var_idx = results_df["Volatility"].idxmin()
max_sharpe_idx = results_df["Sharpe Ratio"].idxmax()
min_var_portfolio = weights_list[min_var_idx]
max_sharpe_portfolio = weights_list[max_sharpe_idx]
portfolio_variance = np.dot(min_var_portfolio, np.dot(cov_matrix, min_var_portfolio))  # Portfolio Variance
#6.1 Diversifiaction Factors
correlation_matrix = returns.corr()
portfolio_std = np.sqrt(max_sharpe_portfolio @ cov_matrix @ max_sharpe_portfolio.T)
diversification_ratio = np.sum(max_sharpe_portfolio * np.sqrt(np.diag(cov_matrix))) / portfolio_std
hhi = np.sum(max_sharpe_portfolio ** 2)
ens = 1 / hhi
#6.2 Advanced Portfolio Metrices
#Beta Calculation
betas = np.array([np.cov(returns[stock], market_returns)[0, 1] / market_returns.var() for stock in stocks])
portfolio_beta = np.dot(max_sharpe_portfolio, betas)
#Alpha Calculation
market_mean_return = market_returns.mean()
alpha = np.dot(max_sharpe_portfolio, mean_returns) - (risk_free_rate + portfolio_beta * (market_mean_return - risk_free_rate))
#Value at Risk (VaR) - 95% Confidence
VaR_95 = np.percentile(np.dot(returns, max_sharpe_portfolio), 5)
VaR_95_pct =VaR_95*100
#Conditional Value at Risk (CVaR)
CVaR_95 = returns.dot(max_sharpe_portfolio)[returns.dot(max_sharpe_portfolio) <= VaR_95].mean()
CVar_95_pct= CVaR_95*100
#Treynor Ratio
treynor_ratio = (np.dot(max_sharpe_portfolio, mean_returns) - risk_free_rate) / portfolio_beta
#Sortino Ratio (Downside Deviation)
downside_returns = returns[returns < 0].fillna(0)
downside_risk = np.sqrt(np.dot(max_sharpe_portfolio, downside_returns.cov()).dot(max_sharpe_portfolio))
sortino_ratio = (np.dot(max_sharpe_portfolio, mean_returns) - risk_free_rate) / downside_risk
#7. Print Metrices
#7.1. Print Diversification Metrices
print("\n📊 Diversification Metrics:")
print(f"HHI: {hhi:.4f} (Higher indicates concentration, lower means diversified)")
print(f"ENS: {ens:.4f} (Higher means more effective stocks in portfolio)")
print(f"Portfolio Variance: {portfolio_variance:.4f} (Lower is better for risk management)")
#7.2. Print Advanced Portfolio Metrices
print(f"\n📊 Additional Portfolio Metrics:")
print(f"📈 Beta: {portfolio_beta:.2f}") #Beta
if portfolio_beta > 1:
    print("⚠️ The portfolio is more volatile than the market, meaning it may experience higher swings.")
elif portfolio_beta < 1:
    print("✅ The portfolio is less volatile than the market, offering more stability.")
else:
    print("🔄 The portfolio moves in line with the market.")

print(f"🏆 Alpha: {alpha:.4f}") #Alpha
if alpha > 0:
    print("✅ The portfolio is generating excess returns above the market-adjusted benchmark.")
else:
    print("⚠️ The portfolio is underperforming relative to market expectations.")

print(f"📉 Value at Risk (95%): {VaR_95_pct:.4f}%") #VaR
print("⚠️ This is the worst expected loss in a single day with 95% confidence.")
print(f"🛡Conditional VaR (95%): {CVar_95_pct:.4f}%") #CVar
print("🔍 CVaR estimates the expected loss in extreme scenarios beyond the VaR threshold.")
print(f"📊 Treynor Ratio: {treynor_ratio:.4f}") #Treynor
if treynor_ratio > 0.5:
    print("✅ The portfolio is providing a good return relative to its systematic risk.")
else:
    print("⚠️ The risk-adjusted return is low, indicating inefficiency.")

print(f"📈 Sortino Ratio: {sortino_ratio:.4f}") #Sortino
if sortino_ratio > 2:
    print("✅ The portfolio has strong returns while minimizing downside risk.")
elif sortino_ratio > 1:
    print("🔍 The portfolio has a reasonable balance of risk and return.")
else:
    print("⚠️ The portfolio has a higher risk of negative returns compared to its rewards.")

#8. Print Portfolios
def print_portfolio_details(name, weights):
    print(f"\n🔹 {name} Portfolio:")
    print("Stock Allocation:")
    for stock, weight in zip(stocks, weights):
        shares = round((investment_amount * weight) / current_prices[stock])
        print(f"{stock}: {weight*100:.2f}% ({shares} shares)")

print_portfolio_details("Minimum Variance", min_var_portfolio)
print_portfolio_details("Maximum Sharpe Ratio", max_sharpe_portfolio)

#########
# 9. Plot Efficient Frontier with CML and Portfolio Markers
plt.figure(figsize=(12, 8))
plt.scatter(results_df['Volatility'], results_df['Return'], c=results_df['Sharpe Ratio'], cmap='viridis', alpha=0.5, label="Portfolios")
plt.colorbar(label='Sharpe Ratio')
# Plot MVP and MSRP
plt.scatter(mvp['Volatility'], mvp['Return'], color='red', marker='*', s=200, label='Minimum Variance Portfolio')
plt.scatter(msrp['Volatility'], msrp['Return'], color='green', marker='*', s=200, label='Maximum Sharpe Ratio Portfolio')
# Capital Market Line (CML)
x = np.linspace(0, results_df["Volatility"].max() * 1.1, 100)
cml = risk_free_rate + msrp["Sharpe Ratio"] * x
plt.plot(x, cml, color="red", linestyle="--", label="Capital Market Line (CML)")
# Plot Random Portfolios
plt.scatter(random_portfolio_1['Volatility'], random_portfolio_1['Return'], color='orange', marker='X', s=150, label='Random Portfolio 1')
plt.scatter(random_portfolio_2['Volatility'], random_portfolio_2['Return'], color='blue', marker='X', s=150, label='Random Portfolio 2')

plt.title('Efficient Frontier with Key Portfolios')
plt.xlabel('Volatility (Standard Deviation)')
plt.ylabel('Expected Return')
plt.legend()
plt.grid(True)
plt.show()
#########################

#8.1. Save Maximum Sharpe Portfolio as Dictionary
max_sharpe_portfolio_dict = {
    stock: round((investment_amount * weight) / current_prices[stock])
    for stock, weight in zip(stocks, max_sharpe_portfolio)}
##############################################################################################################################################################
#9.1 Collect Historical Data
def fetch_data(tickers, start_year, end_year="2025"):
    """Fetch adjusted closing prices for given tickers from Yahoo Finance."""
    start_date = f"{start_year}-01-01"
    end_date = f"{end_year}-03-31"
    data = yf.download(tickers, start=start_date, end=end_date, progress=False)
    
    if isinstance(data.columns, pd.MultiIndex):
        data = data["Close"] if "Close" in data.columns.levels[0] else data["Close"]
    else:
        data = data["Close"] if "Close" in data.columns else data["Close"]

    return data.dropna()

#9.2 Constant Inflation Adjustment
def adjust_for_inflation(value, start_year):
    """Adjust given value for inflation using a hardcoded CPI value."""
    cpi_base = 100  # Assumed CPI in start_year
    cpi_latest = 180  # Assumed CPI in 2025
    return value * (cpi_base / cpi_latest)
# 10. Future Value Adjusted
def calculate_future_value(data, shares_owned):
    """Calculate the future value of shares in 2025."""
    future_prices = data.iloc[-1]
    initial_prices = data.iloc[0]
    portfolio_value = (data * pd.Series(shares_owned)).sum(axis=1)
    final_value = (future_prices * pd.Series(shares_owned)).sum()
    return portfolio_value, final_value, initial_prices, future_prices
#11. Comparing with Indices
def compare_with_indices(shares_owned, start_year, end_year="2025"):
    """Fetch NIFTY 50 and SENSEX data for comparison."""
    nifty = yf.download("^NSEI", start=f"{start_year}-01-01", end=f"{end_year}-03-31", progress=False)["Close"].dropna()
    sensex = yf.download("^BSESN", start=f"{start_year}-01-01", end=f"{end_year}-03-31", progress=False)["Close"].dropna()
    
    nifty_norm = (nifty / nifty.iloc[0]) * 100
    sensex_norm = (sensex / sensex.iloc[0]) * 100
    return nifty_norm, sensex_norm

#12. Inflation Adjusted Return Calculation
def main():
    shares_owned = {stock: round((investment_amount * weight) / current_prices[stock])
    for stock, weight in zip(stocks, max_sharpe_portfolio)}
    start_year = 2005

    print("\nFetching historical data...")
    stock_data = fetch_data(list(shares_owned.keys()), start_year)

    print("\nCalculating future portfolio value...")
    portfolio_value, final_value, initial_prices, future_prices = calculate_future_value(stock_data, shares_owned)

    print("\nFetching NIFTY 50 & SENSEX data for comparison...")
    nifty_norm, sensex_norm = compare_with_indices(shares_owned, start_year)

    inflation_adjusted_final_value = adjust_for_inflation(final_value, start_year)

    initial_investment = sum(initial_prices * pd.Series(shares_owned))
    total_return = ((final_value - initial_investment) / initial_investment) * 100
    real_total_return = ((inflation_adjusted_final_value - initial_investment) / initial_investment) * 100
    cagr = ((final_value / initial_investment) ** (1 / 20)) - 1
    cagr_percent = cagr *100

#13. Printing Portfolio Performance
    print("\n📊 Portfolio Performance:")
    print(f"🎯 Initial Investment: ₹{initial_investment:,.2f}")
    print(f"📈 Final Portfolio Value (2025): ₹{final_value:,.2f}")
    print(f"📉 Inflation-Adjusted Value (2025): ₹{inflation_adjusted_final_value:,.2f}")
    print(f"🚀 Total Return: {total_return:.2f}%")
    print(f"💹 Real Total Return (Inflation-Adjusted): {real_total_return:.2f}%")
    print(f"💹 Compunded Annual Growth Rate (CAGR): {cagr_percent:.2f}%")
#13. Plotting Portfolio Returns with Nifty and sensex
    portfolio_norm = (portfolio_value / portfolio_value.iloc[0]) * 100
    plt.figure(figsize=(12, 6))
    plt.plot(portfolio_norm, label="Your Portfolio", color="blue")
    plt.plot(nifty_norm, label="NIFTY 50", color="red", linestyle="dashed")
    plt.plot(sensex_norm, label="SENSEX", color="green", linestyle="dashed")
    plt.xlabel("Year")
    plt.ylabel("Normalized Value (Base 100)")
    plt.title("Portfolio Performance vs. NIFTY 50 & SENSEX (2005 - 2025)")
    plt.legend()
    plt.grid()
    plt.show()

    
if __name__ == "__main__":
    main()
#############################################################################################################################################################
def compound_growth(initial_value, annual_rate, years):
    return initial_value * (1 + annual_rate) ** years

def inflation_adjusted_value(value, inflation_rate, years):
    return value / (1 + inflation_rate) ** years

# User inputs for flexibility
portfolio_growth_rate = float(input("\nEnter portfolio growth rate (e.g., 0.12 for 12%): "))
nifty_growth_rate = float(input("Enter Nifty growth rate (e.g., 0.10 for 10%): "))
sensex_growth_rate = float(input("Enter Sensex growth rate (e.g., 0.095 for 9.5%): "))
inflation_rate = float(input("Enter inflation rate (e.g., 0.05 for 5%): "))


# Projecting growth over 3, 5, and 10 years
years = [3, 5, 10]
portfolio_values = [compound_growth(investment_amount, portfolio_growth_rate, y) for y in years]
nifty_values = [compound_growth(investment_amount, nifty_growth_rate, y) for y in years]
sensex_values = [compound_growth(investment_amount, sensex_growth_rate, y) for y in years]
inflation_adjusted_portfolio = [inflation_adjusted_value(v, inflation_rate, y) for v, y in zip(portfolio_values, years)]

# Plotting
import matplotlib.pyplot as plt
import numpy as np

plt.figure(figsize=(12, 7))

# Years
years_range = np.arange(0, 11, 1)

# Projections
portfolio_projection = [compound_growth(investment_amount, portfolio_growth_rate, y) for y in years_range]
nifty_projection = [compound_growth(investment_amount, nifty_growth_rate, y) for y in years_range]
sensex_projection = [compound_growth(investment_amount, sensex_growth_rate, y) for y in years_range]

# Plot styles
plt.plot(years_range, portfolio_projection, label='Optimized Portfolio', 
         color='#1f77b4', linestyle='-', linewidth=3, marker='o', markersize=7)

plt.plot(years_range, nifty_projection, label='Nifty 50', 
         color='#ff7f0e', linestyle='--', linewidth=2.5, marker='s', markersize=6)

plt.plot(years_range, sensex_projection, label='Sensex', 
         color='#2ca02c', linestyle='-.', linewidth=2.5, marker='^', markersize=6)

# Labels and title
plt.xlabel('Years', fontsize=14, fontweight='bold')
plt.ylabel('Portfolio Value (₹)', fontsize=14, fontweight='bold')
plt.title('Projected Portfolio Growth vs Nifty & Sensex', fontsize=16, fontweight='bold')

# Grid, legend, and ticks
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=12)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)

# Background
plt.gca().set_facecolor('#f9f9f9')
plt.tight_layout()
plt.show()


# Output final values
for i, y in enumerate(years):
    print(f"\nYear {y} Portfolio Value: ₹{portfolio_values[i]:,.2f}")
    print(f"Year {y} Inflation Adjusted Value: ₹{inflation_adjusted_portfolio[i]:,.2f}\n")

o=input("Press Enter to exit...")



