import os
import json
import asyncio
import websockets
import pandas as pd
import numpy as np
import xgboost as xgb

DERIV_APP_ID = "1089"  # Deriv-এর অফিশিয়াল পাবলিক টেস্ট App ID
SYMBOL = "frxXAUUSD"   # গোল্ড (ফরেক্সের জন্য frxEURUSD ব্যবহার করতে পারেন)

async def fetch_and_train():
    uri = f"wss://https://derivws.com{DERIV_APP_ID}"
    async with websockets.connect(uri) as ws:
        # বিগত ৫০০০টি ৫-মিনিটের (300 সেকেন্ড) ক্যান্ডেল রিকোয়েস্ট
        req = {
            "ticks_history": SYMBOL,
            "adjust_start_time": 1,
            "count": 5000,
            "end": "latest",
            "granularity": 300,
            "style": "candles"
        }
        await ws.send(json.dumps(req))
        res = json.loads(await ws.recv())

        if "error" in res:
            print(f"Deriv API Error: {res['error']['message']}")
            return

        candles = res["candles"]
        df = pd.DataFrame(candles)
        df['time'] = pd.to_datetime(df['epoch'], unit='s')

        # Pure Price Action ফিচার (কোনো ইন্ডিকেটর ছাড়া)
        df['body'] = (df['close'] - df['open']) / df['open']
        df['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / df['open']
        df['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / df['open']
        df['range'] = (df['high'] - df['low']) / df['open']

        for lag in:
            df[f'ret_lag_{lag}'] = df['close'].pct_change(lag)
            df[f'range_lag_{lag}'] = df['range'].pct_change(lag)

        df['hour'] = df['time'].dt.hour

        # টার্গেট: পরের ৩ ক্যান্ডেলে (১৫ মিনিটে) ০.০৮% প্রাইস মুভমেন্ট
        future_ret = df['close'].shift(-3) / df['close'] - 1
        df['target'] = np.select([future_ret > 0.0008, future_ret < -0.0008], [1, 2], default=0)
        df = df.dropna()

        features = [c for c in df.columns if c not in ['epoch', 'time', 'open', 'high', 'low', 'close', 'target']]
        X, y = df[features], df['target']

        model = xgb.XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, objective='multi:softprob', num_class=3)
        model.fit(X, y)
        model.save_model("gold_m5_xgb.json")
        print("✅ Deriv Gold M5 AI Model Trained & Saved Successfully!")

asyncio.run(fetch_and_train())
