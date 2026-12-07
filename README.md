# BTC & XAUUSD Market Intelligence Dashboard

แดชบอร์ดวิเคราะห์ตลาด **Bitcoin (BTC/USD)** และ **Gold Spot (XAU/USD)** แบบเรียลไทม์ พร้อมระบบคำนวณแนวรับ-แนวต้านแบบ Multi-Method Confluence, โมเดลพยากรณ์ราคาวันถัดไป (+1D ML Forecast + Walk-Forward Backtest) และศูนย์รวมข่าวเศรษฐกิจพร้อมวิเคราะห์ Sentiment

An institutional-grade dark trading terminal dashboard for **BTC/USD** and **XAU/USD**, combining live market feeds, interactive candlestick charts, multi-method Support & Resistance detection, 1-day Machine Learning forecasting with walk-forward backtesting, and a real-time financial news sentiment hub.

---

## Features / ฟีเจอร์หลัก

- **Dual-Asset Live Overview**: เปรียบเทียบราคาแบบเรียลไทม์ของ `BTC/USD` และ `XAU/USD` พร้อมการเปลี่ยนแปลง 24 ชม., แนวรับ-แนวต้านที่ใกล้ที่สุด (`S1` / `R1`), เป้าหมายพยากรณ์ +1D และ News Sentiment
- **Interactive Candlestick Chart**: กราฟแท่งเทียน TradingView Lightweight Charts รองรับ Timeframe `1H`, `4H`, `1D` พร้อม Volume, เส้น `EMA 20/50/200`, เส้นแนวรับ-แนวต้าน (`S1–S4`, `R1–R4`) และช่วงคาดการณ์ `P10 / P50 / P90`
- **Multi-Method Support & Resistance Engine**: ผสาน Swing High/Low Clustering, Classic & Fibonacci Pivot Points, Dynamic EMAs และแนวเลขกลมทางจิตวิทยา (Psychological Round Numbers)
- **1-Day ML Forecast & Regime Detection**: พยากรณ์ราคาปิดวันถัดไปด้วย Ensemble (`LightGBM Quantile P10/P50/P90` + `Ridge Regression`), ตรวจจับภาวะตลาดด้วย `Gaussian HMM`, แสดง Top 5 Feature Importances และผล Walk-Forward Backtest 60 วัน
- **Financial News & Sentiment Hub**: ดึงข่าวจาก RSS ฟรีหลายแหล่งแบบขนาน พร้อมจัดหมวดหมู่ `Bullish / Bearish / Neutral` และแท็กเหตุการณ์สำคัญ (`FED/FOMC`, `CPI/INFLATION`, `ETF`, `GEOPOLITICS`, `REGULATION`)
- **Resilient Data Pipeline & Caching**: ระบบ Fallback หลายชั้น (Binance / Yahoo Finance / Stooq / Synthetic Fallback) พร้อม Thread-Safe TTL Cache ทำให้ Auto-Refresh ทุก 60 วินาทีทำงานได้รวดเร็ว

---

## Architecture / โครงสร้างโปรเจกต์

```text
.
├── run.py                            # Uvicorn launcher (http://127.0.0.1:8000)
├── app/
│   ├── config.py                     # Symbols, timeframes, TTLs, RSS feeds & sentiment lexicons
│   ├── models.py                     # Pydantic v2 response schemas
│   ├── main.py                       # FastAPI app, REST endpoints, analytics TTL cache & static mount
│   └── services/
│       ├── market_data.py            # Live OHLCV & ticker fetchers with fallback + TTL cache
│       ├── support_resistance.py     # Confluence S/R engine & EMA series calculator
│       ├── forecaster.py             # LightGBM Quantile + Ridge + HMM 1D forecast & backtest
│       └── news_service.py           # Parallel RSS news aggregator, sentiment & macro tagger
├── static/
│   ├── index.html                    # Dark trading terminal UI (Thai + English)
│   ├── styles.css                    # Responsive dark terminal styling
│   └── app.js                        # Chart rendering, polling, filters & interactive state
└── tests/
    ├── test_api.py                   # End-to-end FastAPI endpoint tests
    ├── test_news_service.py          # News parsing, deduplication & sentiment tests
    ├── test_support_resistance.py    # S/R engine & EMA tests
    └── test_forecaster.py            # ML forecast, monotonicity & backtest tests
```

---

## Quick Start / วิธีรันใช้งาน

1. ตรวจสอบว่าติดตั้ง Python 3.12 และแพ็กเกจหลักเรียบร้อย (`fastapi`, `uvicorn`, `requests`, `numpy`, `scipy`, `scikit-learn`, `lightgbm`, `hmmlearn`, `pydantic`). ระบบถูกออกแบบเป็น **pandas-free runtime** เพื่อความเบา รวดเร็ว และเข้ากันได้กับสภาพแวดล้อม Windows ที่จำกัดการโหลด Cython DLL.
2. รันเซิร์ฟเวอร์จากโฟลเดอร์โปรเจกต์:

```powershell
python run.py
```

3. เปิดเบราว์เซอร์ไปที่:
   - **Dashboard**: `http://127.0.0.1:8000`
   - **Swagger API Docs**: `http://127.0.0.1:8000/docs`

รองรับการตั้งค่าผ่าน Environment Variables (Optional):

```powershell
$env:HOST="127.0.0.1"
$env:PORT="8000"
python run.py
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | หน้าเว็บ Dashboard (`static/index.html`) |
| `GET` | `/api/health` | ตรวจสอบสถานะระบบ, เวลา UTC และสถิติ Cache |
| `GET` | `/api/overview?force=false` | ข้อมูลสรุปทั้ง `BTC` และ `XAUUSD` แบบ Concurrent |
| `GET` | `/api/asset/{symbol}?timeframe=1d&force=false` | ข้อมูลครบชุดของสินทรัพย์ (`BTC` หรือ `XAUUSD`, `timeframe`: `1h` / `4h` / `1d`) ได้แก่ Ticker, Candles, EMAs, S/R และ 1D Forecast |
| `GET` | `/api/news?asset=ALL&sentiment=ALL&force=false` | รายการข่าวและสรุป Sentiment (`asset`: `ALL`/`BTC`/`XAUUSD`/`MACRO`, `sentiment`: `ALL`/`Bullish`/`Bearish`/`Neutral`) |

---

## S/R & ML Forecast Methodology / หลักการคำนวณ

### 1. Support & Resistance Engine
- **Swing High / Swing Low Clustering**: ค้นหาจุดกลับตัวด้วย `scipy.signal.find_peaks` และรวมกลุ่มระดับราคาที่อยู่ภายในระยะ `0.6 × ATR(14)` พร้อมให้คะแนนจากจำนวนครั้งที่ทดสอบ (Touches), ความสดใหม่ (Recency Decay) และ Volume
- **Pivot Points**: คำนวณ Classic & Fibonacci Pivots (`PP`, `R1–R3`, `S1–S3`) จากแท่งราคารายวันก่อนหน้าและอิทธิพลระดับสัปดาห์
- **Dynamic & Psychological Levels**: ผสาน `EMA 20 / 50 / 200` และระดับเลขกลม (`1,000` สำหรับ BTC, `50` สำหรับ XAUUSD) แล้วคัดแยกเป็น `R1–R4` (เหนือราคาปัจจุบัน) และ `S1–S4` (ต่ำกว่าราคาปัจจุบัน)

### 2. 1-Day Ensemble ML Forecast (Strict No-Lookahead)
- **Feature Engineering**: Lagged log returns (`1d–20d`), `RSI(14)`, `MACD`, `ROC(10)`, `ATR(14)/Close`, Bollinger `%B` & Width, Rolling Volatility, ระยะห่างจาก `EMA 20/50/200`, Relative Volume และ Cyclical Day-of-Week
- **Market Regime (HMM)**: ใช้ 3-state `GaussianHMM` บน `[return_1d, vol_10]` เพื่อจำแนกภาวะตลาด (`แนวโน้มขาขึ้น`, `แนวโน้มขาลง`, `ไซด์เวย์ / ผันผวนสูง`)
- **Ensemble & Quantile Bands**:
  - `LightGBM Quantile Regressor` (`alpha = 0.10, 0.50, 0.90`)
  - `StandardScaler + Ridge Regression`
  - น้ำหนักผสม: `0.70 × LightGBM P50 + 0.30 × Ridge` พร้อมบังคับลำดับ `range_low_p10 <= predicted_close <= range_high_p90`
- **Walk-Forward Backtest (60 วัน)**: ประเมินผลแบบ Expanding Window โดยไม่มีการมองอนาคต (No Lookahead) รายงานค่า `Directional Accuracy %`, `MAE`, `MAPE %` และ `P10–P90 Band Coverage %`

> **Disclaimer / คำเตือน**: การพยากรณ์นี้คำนวณจากโมเดลสถิติและ Machine Learning เพื่อประกอบการวิเคราะห์และการศึกษาเท่านั้น ไม่ใช่คำแนะนำในการลงทุน (Not financial advice).

---

## Running Tests / การรันชุดทดสอบ

```powershell
python -m unittest discover -s tests -v
```
