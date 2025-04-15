from pycoingecko import CoinGeckoAPI
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import joblib
from tensorflow.keras.models import load_model

model = load_model('btc_forecast_model.keras')
scaler = joblib.load('btc_scaler.pkl')
features = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']

cg = CoinGeckoAPI()

ohlc = cg.get_coin_ohlc_by_id(id='bitcoin', vs_currency='usd', days=30)
df_ohlc = pd.DataFrame(ohlc, columns=['timestamp', 'Open', 'High', 'Low', 'Close'])
df_ohlc['timestamp'] = pd.to_datetime(df_ohlc['timestamp'], unit='ms')
df_ohlc['Adj Close'] = df_ohlc['Close']
df_ohlc['date'] = df_ohlc['timestamp'].dt.date

from_ts = int((datetime.now() - timedelta(days=30)).timestamp())
to_ts = int(datetime.now().timestamp())

market_data = cg.get_coin_market_chart_range_by_id(
    id='bitcoin',
    vs_currency='usd',
    from_timestamp=from_ts,
    to_timestamp=to_ts
)

volume_data = market_data['total_volumes']
df_vol = pd.DataFrame(volume_data, columns=['timestamp', 'Volume'])
df_vol['timestamp'] = pd.to_datetime(df_vol['timestamp'], unit='ms')
df_vol['date'] = df_vol['timestamp'].dt.date

df_vol = df_vol.groupby('date').last().reset_index()

df = pd.merge(df_ohlc, df_vol, on='date', how='inner')

df_final = df[['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']].copy()
df_final = df_final.tail(30)

scaled_input = scaler.transform(df_final)

X_input = scaled_input.reshape(1, 30, len(features))

prediction = model.predict(X_input)
scaled_pred = prediction[0][0]

dummy = np.zeros((1, len(features)))
dummy[0, features.index('Close')] = scaled_pred
predicted_close = scaler.inverse_transform(dummy)[0, features.index('Close')]

print(f"📈 Predicted BTC Close Price for Tomorrow: ${predicted_close:,.2f}")