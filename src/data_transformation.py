import pandas as pd
import numpy as np


def calculate_technical_indicators(df):
    """Calculate technical indicators for each stock."""
    df = df.copy()
    df = df.sort_values(['symbol', 'date']).reset_index(drop=True)
    
    print("Calculating technical indicators...")
    
    result = []
    for symbol in df['symbol'].unique():
        stock = df[df['symbol'] == symbol].copy()
        
        # Moving Averages
        stock['sma_5'] = stock['close'].rolling(window=5).mean()
        stock['sma_20'] = stock['close'].rolling(window=20).mean()
        stock['sma_50'] = stock['close'].rolling(window=50).mean()
        stock['ema_12'] = stock['close'].ewm(span=12, adjust=False).mean()
        stock['ema_26'] = stock['close'].ewm(span=26, adjust=False).mean()
        
        # MACD
        stock['macd'] = stock['ema_12'] - stock['ema_26']
        stock['macd_signal'] = stock['macd'].ewm(span=9, adjust=False).mean()
        
        # RSI (Relative Strength Index)
        delta = stock['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / (loss + 1e-10)
        stock['rsi'] = 100 - (100 / (1 + rs))
        
        # Bollinger Bands
        stock['bb_middle'] = stock['close'].rolling(window=20).mean()
        bb_std = stock['close'].rolling(window=20).std()
        stock['bb_upper'] = stock['bb_middle'] + (bb_std * 2)
        stock['bb_lower'] = stock['bb_middle'] - (bb_std * 2)
        stock['bb_width'] = (stock['bb_upper'] - stock['bb_lower']) / stock['bb_middle']
        
        # Volatility
        stock['daily_return'] = stock['close'].pct_change()
        stock['volatility_20'] = stock['daily_return'].rolling(window=20).std() * np.sqrt(252)
        
        # Volume indicators
        stock['volume_sma'] = stock['volume'].rolling(window=20).mean()
        stock['volume_ratio'] = stock['volume'] / (stock['volume_sma'] + 1)
        
        # Price momentum
        stock['momentum_5'] = stock['close'].pct_change(periods=5)
        stock['momentum_20'] = stock['close'].pct_change(periods=20)
        
        # Target: will price go up tomorrow?
        stock['next_day_return'] = stock['close'].shift(-1) / stock['close'] - 1
        stock['target'] = (stock['next_day_return'] > 0).astype(int)
        
        result.append(stock)
    
    df_transformed = pd.concat(result, ignore_index=True)
    
    # Drop NaN rows from rolling calculations
    before = len(df_transformed)
    df_transformed = df_transformed.dropna()
    print(f"Dropped {before - len(df_transformed)} rows with NaN from rolling windows")
    
    # Save
    df_transformed.to_csv('data/processed/stocks_features.csv', index=False)
    print(f"Transformed data saved: {len(df_transformed)} rows, {df_transformed.shape[1]} columns")
    
    return df_transformed


if __name__ == "__main__":
    df = pd.read_csv('data/raw/all_stocks.csv')
    df_feat = calculate_technical_indicators(df)
    print(f"\nFeatures: {df_feat.columns.tolist()}")