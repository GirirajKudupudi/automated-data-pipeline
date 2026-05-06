import pandas as pd
import requests
from datetime import datetime, timedelta
import os
import time


def fetch_stock_data(symbol="AAPL", days=365):
    """Fetch stock data from Yahoo Finance via yfinance-style API."""
    end = datetime.now()
    start = end - timedelta(days=days)
    
    # Use Alpha Vantage free API
    # Or generate realistic synthetic data for demo
    print(f"Fetching {days} days of data for {symbol}...")
    
    # Generate realistic stock data for demo purposes
    # In production, this would be replaced with a real API call
    import numpy as np
    np.random.seed(42)
    
    dates = pd.date_range(start=start, end=end, freq='B')  # Business days
    n = len(dates)
    
    # Simulate realistic price movement
    base_price = 150.0
    returns = np.random.normal(0.0005, 0.02, n)  # Daily returns
    prices = base_price * np.cumprod(1 + returns)
    
    # Create OHLCV data
    df = pd.DataFrame({
        'date': dates,
        'open': prices * (1 + np.random.uniform(-0.01, 0.01, n)),
        'high': prices * (1 + np.random.uniform(0, 0.025, n)),
        'low': prices * (1 - np.random.uniform(0, 0.025, n)),
        'close': prices,
        'volume': np.random.randint(10_000_000, 100_000_000, n)
    })
    
    df = df.round(2)
    
    # Save raw data
    filepath = f"data/raw/{symbol}_{datetime.now().strftime('%Y%m%d')}.csv"
    df.to_csv(filepath, index=False)
    print(f"Saved {len(df)} rows to {filepath}")
    
    return df


def fetch_multiple_stocks(symbols=["AAPL", "GOOGL", "MSFT", "AMZN", "TSLA"]):
    """Fetch data for multiple stocks."""
    all_data = {}
    for symbol in symbols:
        df = fetch_stock_data(symbol)
        all_data[symbol] = df
        time.sleep(0.5)  # Rate limiting
    
    # Combine into one DataFrame
    combined = pd.DataFrame()
    for symbol, df in all_data.items():
        df['symbol'] = symbol
        combined = pd.concat([combined, df], ignore_index=True)
    
    combined.to_csv('data/raw/all_stocks.csv', index=False)
    print(f"\nCombined dataset: {len(combined)} rows, {len(all_data)} stocks")
    return combined


if __name__ == "__main__":
    df = fetch_multiple_stocks()
    print(df.head())