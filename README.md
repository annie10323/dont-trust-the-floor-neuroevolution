# 🧬 Don't Trust The Floor — Neuroevolution AI

> 以 **神經演化（Neuroevolution）** 訓練 AI 挑戰詐欺型平台跳躍遊戲 *Don't Trust The Floor*，提供 **Python (`uv` + NumPy + Pygame)** 與 **HTML5 Canvas** 雙版本即時視覺化，並附帶完整實驗分析小論文。

- 🎮 **線上展示頁面（GitHub Pages）**：`https://annie10323.github.io/dont-trust-the-floor-neuroevolution/`
- 📄 **研究小論文（網頁版 / PDF）**：[paper.html](paper.html) ｜ [neuroevolution_paper.pdf](neuroevolution_paper.pdf)

---

## ✨ 專案特色

1. **詐欺型平台跳躍環境（5 關卡）**：
   - **Level 1**：踩踏即墜落的陷阱地板、會逃跑的終點旗幟
   - **Level 2**：觸發式隱藏尖刺
   - **Level 3**：通過中線後秘密反轉「左 / 右」控制鍵
   - **Level 4**：持續迫降天花板與封閉高牆（需反向走出左側邊界繞回終點）
   - **Level 5**：雙重懸空跳躍與掉落窄橋
2. **Neuroevolution 核心架構 (`12 → 16 → 3`)**：
   - **輸入層（12 維）**：座標、速度、接地狀態、終點相對向量、前方兩步地板探測、最近可見尖刺距離、天花板安全距離、控制反轉旗標。
   - **隱藏層（16 節點）**：`tanh` 激活函數。
   - **輸出層（3 節點）**：`sigmoid` 激活，對應 `Left` / `Right` / `Jump`。
   - **遺傳演算法**：族群大小 50、菁英保留（Top 4）、錦標賽選擇（`k=4`）、均勻交配與高斯突變。
3. **雙平台執行模式**：
   - **Python Pygame 視覺化 + 無頭高速訓練**：透過 `uv` 管理 `.venv` 虛擬環境。
   - **網頁版即時訓練**：開啟 `index.html` 點擊「🤖 啟動 AI 訓練模式」即可在瀏覽器觀看 50 隻演化體平行學習與即時神經網路激活圖。

---

## 🚀 快速開始（Python + `uv`）

### 1. 建立環境並安裝套件
```powershell
uv venv .venv --python 3.11
uv pip install numpy pygame
```

### 2. 啟動 Pygame 視覺化訓練視窗
```powershell
.\.venv\Scripts\python.exe -m ai_python.train
```
- `Space`：暫停 / 繼續
- `1` / `2` / `3` / `4`：切換模擬速度（1x / 3x / 10x / 40x）
- `N`：跳至下一代 ｜ `R`：重置演化 ｜ `F1`–`F5`：切換指定關卡

### 3. 執行終端機高速無頭訓練（Headless）
```powershell
.\.venv\Scripts\python.exe -m ai_python.train --headless --generations 60
```

---

## 📊 實驗結果摘要（`seed = 42`，每關 60 世代）

| 關卡 | 主要陷阱機制 | 首次通關世代 | 最高適應度 | 第 60 代通關數 |
| :--- | :--- | :---: | :---: | :---: |
| **Level 1** | 墜落地板、逃跑終點 | Gen 1 | 1895.0 | 41 / 50 |
| **Level 2** | 雙重隱藏尖刺 | Gen 7 | 1827.0 | 6 / 50 |
| **Level 3** | 左右控制反轉 + 尖刺 | Gen 56 | 1738.1 | 1 / 50 |
| **Level 4** | 迫降天花板 + 左側繞回 | Gen 1 | 2049.0 | 22 / 50 |
| **Level 5** | 掉落窄橋 + 雙重跳躍 | 未通關 (>60) | 404.2 | 0 / 50 |

詳細實驗設計、演化曲線圖與局部最佳解討論請見 [neuroevolution_paper.pdf](neuroevolution_paper.pdf)。

---

## 📁 專案結構
```text
dont-trust-the-floor-neuroevolution/
├── ai_python/
│   ├── game_env.py          # Python 遊戲物理與 12 維感測器
│   ├── neuroevolution.py    # NumPy 神經網路與遺傳演算法
│   └── train.py             # Pygame 視覺化與無頭訓練主程式
├── index.html               # 網頁版遊戲與 AI 展示頁面
├── neuroevolution.js        # 網頁版 Neuroevolution 實作
├── paper.html               # 研究小論文網頁版
├── neuroevolution_paper.pdf # 研究小論文 PDF
├── generate_paper.py        # 論文與 SVG 圖表生成腳本
├── experiment_results.json  # 60 世代實驗數據
└── pyproject.toml           # uv / Python 專案設定
```

## License
MIT
