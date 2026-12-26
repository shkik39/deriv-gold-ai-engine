import os
import json
import asyncio
import websockets
import pandas as pd
import numpy as np
import xgboost as xgb

DERIV_TOKEN = os.environ.get("DERIV_TOKEN")
DERIV_APP_ID = "1089"
SYMBOL = "frxXAUUSD"
STAKE_AMOUNT = 10      # প্রতি ট্রেডে ১০ ডলার স্টেক
MULTIPLIER = 100       # 100x লিভারেজ
STOP_LOSS = 5          # ৫ ডলার লস হলে অটো ক্লোজ
TAKE_PROFIT = 10       # ১০ ডলার লাভ হলে অটো ক্লোজ
CONFIDENCE_THRESHOLD = 0.70

async def run_live_bot():
    if not os.path.exists("gold_m5_xgb.json"):
        print("❌ Model file not found! Run training workflow first.")
        return

    uri = f"wss://https://derivws.com{DERIV_APP_ID}"
    async with websockets.connect(uri) as ws:
        # ১. API Token দিয়ে অথরাইজ করা
        await ws.send(json.dumps({"authorize": DERIV_TOKEN}))
        auth_res = json.loads(await ws.recv())
        if "error" in auth_res:
            print(f"❌ Auth Error: {auth_res['error']['message']}")
            return
        print(f"Connected to Deriv Account: {auth_res['authorize']['loginid']} | Balance: {auth_res['authorize']['balance']}")

        # ২. আগে থেকে কোনো ওপেন ট্রেড আছে কি না চেক করা
        await ws.send(json.dumps({"portfolio": 1}))
        port_res = json.loads(await ws.recv())
        contracts = port_res.get("portfolio", {}).get("contracts", [])
        if any(c.get("symbol") == SYMBOL for c in contracts):
            print("⏳ Active trade already running on Gold. Skipping...")
            return

        # ৩. সর্বশেষ ২৫টি ৫-মিনিটের ক্যান্ডেল আনা
        await ws.send(json.dumps({
            "ticks_history": SYMBOL,
            "count": 25,
            "end": "latest",
            "granularity": 300,
            "style": "candles"
        }))
        candle_res = json.loads(await ws.recv())
        df = pd.DataFrame(candle_res["candles"]).iloc[:-1].copy()
        df['time'] = pd.to_datetime(df['epoch'], unit='s')

        df['body'] = (df['close'] - df['open']) / df['open']
        df['upper_wick'] = (df['high'] - df[['open', 'close']].max(axis=1)) / df['open']
        df['lower_wick'] = (df[['open', 'close']].min(axis=1) - df['low']) / df['open']
        df['range'] = (df['high'] - df['low']) / df['open']

        for lag in:
            df[f'ret_lag_{lag}'] = df['close'].pct_change(lag)
            df[f'range_lag_{lag}'] = df['range'].pct_change(lag)

        df['hour'] = df['time'].dt.hour
        df = df.dropna()

        features = [c for c in df.columns if c not in ['epoch', 'time', 'open', 'high', 'low', 'close']]
        X_live = df[features].iloc[[-1]]

        # ৪. AI প্রেডিকশন
        model = xgb.XGBClassifier()
        model.load_model("gold_m5_xgb.json")
        probs = model.predict_proba(X_live)[0]
        hold_p, buy_p, sell_p = probs[0], probs[1], probs[2]
        print(f"AI Probabilities -> HOLD: {hold_p:.2f} | BUY: {buy_p:.2f} | SELL: {sell_p:.2f}")

        contract_type = None
        if buy_p >= CONFIDENCE_THRESHOLD:
            contract_type = "MULTUP"   # BUY (Price Up)
        elif sell_p >= CONFIDENCE_THRESHOLD:
            contract_type = "MULTDOWN" # SELL (Price Down)

        # ৫. অর্ডার প্লেস করা
        if contract_type:
            buy_req = {
                "buy": 1,
                "price": STAKE_AMOUNT,
                "parameters": {
                    "amount": STAKE_AMOUNT,
                    "basis": "stake",
                    "contract_type": contract_type,
                    "currency": "USD",
                    "multiplier": MULTIPLIER,
                    "symbol": SYMBOL,
                    "limit_order": {
                        "stop_loss": STOP_LOSS,
                        "take_profit": TAKE_PROFIT
                    }
                }
            }
            await ws.send(json.dumps(buy_req))
            trade_res = json.loads(await ws.recv())
            if "error" in trade_res:
                print(f"❌ Trade Failed: {trade_res['error']['message']}")
            else:
                print(f"🚀 {contract_type} Trade Executed! Contract ID: {trade_res['buy']['contract_id']}")

asyncio.run(run_live_bot())
