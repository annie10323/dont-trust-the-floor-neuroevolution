"""Generate the academic mini-paper HTML and export it to PDF."""

from __future__ import annotations

import json
from pathlib import Path


def build_svg_chart(data: dict) -> str:
    w, h = 640, 250
    pad_l, pad_r, pad_t, pad_b = 55, 20, 22, 38
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    max_y = 2200.0
    colors = {
        "L1": "#10b981",
        "L2": "#3b82f6",
        "L3": "#f59e0b",
        "L4": "#8b5cf6",
        "L5": "#ef4444",
    }

    lines = [
        f'<svg viewBox="0 0 {w} {h}" xmlns="http://www.w3.org/2000/svg" '
        f'style="width:100%;max-width:640px;height:auto;font-family:sans-serif;font-size:11px;">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#f9fafb" stroke="#d1d5db" rx="6"/>',
    ]

    for yv in [0, 500, 1000, 1500, 2000]:
        yy = pad_t + plot_h - (yv / max_y) * plot_h
        lines.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" '
            f'stroke="#e5e7eb" stroke-dasharray="3,3"/>'
        )
        lines.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" fill="#4b5563">{yv}</text>')

    for gx in [1, 10, 20, 30, 40, 50, 60]:
        xx = pad_l + ((gx - 1) / 59.0) * plot_w
        lines.append(f'<text x="{xx:.1f}" y="{h - 14}" text-anchor="middle" fill="#4b5563">{gx}</text>')

    lines.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 2}" text-anchor="middle" '
        f'fill="#374151" font-weight="bold">Generation (世代)</text>'
    )
    lines.append(
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'fill="#374151" font-weight="bold" transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">Best Fitness</text>'
    )

    for lvl_key, color in colors.items():
        pts = []
        for item in data[lvl_key]["history"]:
            xx = pad_l + ((item["gen"] - 1) / 59.0) * plot_w
            yy = pad_t + plot_h - (item["best"] / max_y) * plot_h
            pts.append(f"{xx:.1f},{yy:.1f}")
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(pts)}"/>')

    lx = pad_l + 14
    for idx, (lvl_key, color) in enumerate(colors.items()):
        x0 = lx + idx * 92
        lines.append(f'<rect x="{x0}" y="{pad_t + 4}" width="12" height="4" fill="{color}"/>')
        lines.append(f'<text x="{x0 + 16}" y="{pad_t + 10}" fill="#1f2937" font-weight="bold">{lvl_key}</text>')

    lines.append("</svg>")
    return "\n".join(lines)


def main() -> None:
    data = json.loads(Path("experiment_results.json").read_text(encoding="utf-8"))
    svg_chart = build_svg_chart(data)

    html = f"""<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<title>以神經演化演算法訓練 AI 遊玩詐欺型平台跳躍遊戲之研究</title>
<style>
  @page {{ size: A4; margin: 16mm 17mm 18mm 17mm; }}
  body {{
    font-family: "Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", sans-serif;
    color: #111827;
    line-height: 1.64;
    font-size: 10pt;
    margin: 0;
  }}
  header {{
    text-align: center;
    border-bottom: 2px solid #1f2937;
    padding-bottom: 10px;
    margin-bottom: 14px;
  }}
  h1 {{ font-size: 15.5pt; margin: 0 0 4px 0; color: #111827; }}
  .subtitle {{ font-size: 10pt; color: #4b5563; margin-bottom: 4px; }}
  .meta {{ font-size: 8.8pt; color: #6b7280; }}
  .abstract-box {{
    background: #f3f4f6;
    border-left: 4px solid #3b82f6;
    padding: 9px 13px;
    margin-bottom: 14px;
    font-size: 9.5pt;
  }}
  h2 {{
    font-size: 12pt;
    color: #1e3a8a;
    border-bottom: 1px solid #d1d5db;
    padding-bottom: 2px;
    margin-top: 14px;
    margin-bottom: 6px;
  }}
  h3 {{ font-size: 10.3pt; color: #1f2937; margin: 8px 0 3px 0; }}
  p {{ margin: 0 0 7px 0; text-align: justify; }}
  ul {{ margin: 3px 0 8px 20px; padding: 0; }}
  li {{ margin-bottom: 2px; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 12px 0;
    font-size: 9pt;
    page-break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #d1d5db;
    padding: 5px 7px;
    text-align: center;
  }}
  th {{ background: #e5e7eb; font-weight: bold; }}
  .fig {{
    text-align: center;
    margin: 10px 0;
    page-break-inside: avoid;
  }}
  .fig-cap {{ font-size: 8.8pt; color: #4b5563; margin-top: 3px; }}
  code {{
    font-family: Consolas, monospace;
    background: #f3f4f6;
    padding: 1px 4px;
    border-radius: 3px;
    font-size: 8.8pt;
  }}
</style>
</head>
<body>
  <header>
    <h1>以神經演化（Neuroevolution）訓練 AI 遊玩詐欺型平台跳躍遊戲之研究</h1>
    <div class="subtitle">Training an AI Agent to Play "Don't Trust The Floor" via Neuroevolution</div>
    <div class="meta">環境建置：Python 3.11 (.venv via uv) · NumPy 2.4.6 · Pygame 2.6.1 ｜ 實驗日期：2026-12-12</div>
  </header>

  <div class="abstract-box">
    <strong>摘要（Abstract）</strong><br>
    傳統平台跳躍遊戲多具備可預測的靜態地形，然而「詐欺型平台跳躍遊戲」（Troll Platformer）如 <em>Don't Trust The Floor</em>，刻意透過突然掉落的地板、會逃跑的終點旗幟、隱藏彈出尖刺、操作鍵反轉與迫降天花板等反直覺機制誤導玩家。本研究利用 Python 與 <code>uv</code> 建置獨立虛擬環境，完整移植該遊戲之 5 個關卡物理引擎，並設計一套基於<strong>神經演化（Neuroevolution）</strong>的無監督學習框架：以 12 維環境感測器作為輸入、16 個隱藏神經元（<code>tanh</code> 激活）與 3 個動作輸出（左移、右移、跳躍，<code>sigmoid</code> 激活）組成前饋神經網路，搭配族群大小為 50 的遺傳演算法（菁英保留、錦標賽選擇、均勻交配與高斯突變）進行演化。實驗結果顯示，AI 在 60 個世代內成功突破第 1、2、3、4 關（分別於第 1、7、56、1 代首次通關），驗證了神經演化在非平穩陷阱環境中的適應能力；同時針對第 5 關因局部最佳解導致未通關的現象，本文亦提出獎勵塑形與拓撲演化之改進方向。
  </div>

  <h2>1. 介紹（Introduction）</h2>
  <p>
    遊戲人工智慧（Game AI）長期以來是測試決策演算法與控制策略的重要基準。不同於規則明確的棋類或傳統 2D 捲軸遊戲，<em>Don't Trust The Floor</em> 屬於「詐欺型（Level-Devil 風格）」平台跳躍遊戲，其核心設計哲學在於打破玩家對環境物理與操作回饋的先驗假設。遊戲共包含 5 個關卡，各自設有特定陷阱：第 1 關包含踩踏後墜落的地板與會逃跑的終點；第 2 關設有觸發式隱藏尖刺；第 3 關會在角色通過中線後將「左、右」控制反轉；第 4 關以持續下降的天花板與封閉高牆迫使玩家反方向走出畫面左側邊界並繞回終點；第 5 關則結合雙重懸空跳躍與掉落橋梁。
  </p>
  <p>
    由於此類遊戲存在高稀疏獎勵、突然狀態跳變以及控制反轉等非線性動態，若採用傳統有限狀態機（FSM）或人工撰寫規則，極易因陷阱觸發而失效。本研究透過 <code>uv</code> 管理 Python 3.11 <code>.venv</code> 虛擬環境，實作輕量級 Neuroevolution 訓練系統，探討固定拓撲前饋神經網路在無梯度反向傳播的情況下，如何僅依靠適應度演化學會應對各類詐欺機制。
  </p>

  <h2>2. 方法（Method）</h2>
  <h3>2.1 遊戲環境與感測器設計</h3>
  <p>
    在 <code>ai_python/game_env.py</code> 中，我們以 60 FPS 離散步進完整重現 <code>720 × 380</code> 畫布之物理參數（重力加速度 <code>0.52</code>、水平速度 <code>±4.2</code>、跳躍初速 <code>-9.6</code> 與 6 幀土狼時間 Coyote Time），每回合上限設為 540 幀，並加入停滯偵測（連續 160 幀水平位移小於 3 像素即提前終止）以加速演化。神經網路接收 12 維正規化環境特徵向量：
  </p>
  <ul>
    <li><strong>自身運動狀態（5 維）</strong>：正規化座標 <code>x/720</code>、<code>y/380</code>，速度 <code>vx/5</code>、<code>vy/12</code>，以及是否接地 <code>on_ground</code>。</li>
    <li><strong>目標相對向量（2 維）</strong>：角色與終點旗幟之相對距離 <code>(goal.x - x)/720</code> 與 <code>(goal.y - y)/380</code>。</li>
    <li><strong>地形與危險探測（5 維）</strong>：前方 16px 與 48px 之地板存在探測（<code>+1</code> 有地板 / <code>-1</code> 懸崖）、最近可見尖刺水平距離、與下降天花板之垂直安全距離，以及控制反轉旗標 <code>inverted</code>。</li>
  </ul>

  <h3>2.2 神經網路架構與遺傳演算法</h3>
  <p>
    於 <code>ai_python/neuroevolution.py</code> 中，每個個體由 <code>12 → 16 → 3</code> 之全連接前饋神經網路控制，隱藏層採用雙曲正切函數 <code>tanh</code>，輸出層採用 <code>sigmoid</code> 並以閾值 <code>0.5</code> 轉換為布林動作（左移、右移、跳躍）。族群規模固定為 <code>N = 50</code>，每代演化流程如下：
  </p>
  <ul>
    <li><strong>適應度函數（Fitness）</strong>：一般關卡依據角色抵達之最大水平距離 <code>max_x - 46</code> 計分；第 4 關則獎勵向左移動並於成功繞回右側後給予 <code>600</code> 分基底與接近終點獎勵；所有關卡成功觸及終點皆額外獲得 <code>1000 + 0.5 × 剩餘幀數</code>，死亡則扣除 <code>10</code> 分。</li>
    <li><strong>選擇與繁殖</strong>：每代直接保留前 4 名菁英個體（Elitism）並注入 1 名全新隨機個體維持多樣性；其餘 45 名子代透過 <code>k = 4</code> 錦標賽選擇雙親，進行權重矩陣均勻交配（Uniform Crossover），並以突變率 <code>0.14</code>、強度 <code>0.45</code> 的高斯雜訊（10% 機率直接重置權重）進行突變。</li>
  </ul>

  <h2>3. 結果（Result）</h2>
  <p>
    為確保實驗可重現性，我們固定隨機種子 <code>seed = 42</code>，針對 5 個關卡各自獨立執行 60 個世代之無頭訓練（每代族群數 50），紀錄各世代最高適應度、平均適應度與首次通關世代，結果彙整如下表與圖 1。
  </p>

  <table>
    <thead>
      <tr>
        <th>關卡</th>
        <th>主要詐欺 / 陷阱機制</th>
        <th>首次通關世代</th>
        <th>最高適應度</th>
        <th>第 60 代通關數</th>
        <th>第 60 代平均適應度</th>
      </tr>
    </thead>
    <tbody>
      <tr><td>Level 1</td><td>墜落地板、逃跑終點旗幟</td><td>Gen 1</td><td>1895.0</td><td>41 / 50</td><td>1591.0</td></tr>
      <tr><td>Level 2</td><td>雙重觸發式隱藏尖刺</td><td>Gen 7</td><td>1827.0</td><td>6 / 50</td><td>491.5</td></tr>
      <tr><td>Level 3</td><td>半途左右控制反轉 + 尖刺</td><td>Gen 56</td><td>1738.1</td><td>1 / 50</td><td>167.6</td></tr>
      <tr><td>Level 4</td><td>迫降天花板 + 左側邊界繞回</td><td>Gen 1</td><td>2049.0</td><td>22 / 50</td><td>1187.3</td></tr>
      <tr><td>Level 5</td><td>懸空窄橋梁掉落 + 雙重跳躍</td><td>未通關 (&gt;60)</td><td>404.2</td><td>0 / 50</td><td>208.6</td></tr>
    </tbody>
  </table>

  <div class="fig">
    {svg_chart}
    <div class="fig-cap">圖 1：Level 1 至 Level 5 於 60 個演化世代中之最佳適應度（Best Fitness）變化曲線。</div>
  </div>

  <h2>4. 討論（Discussion）</h2>
  <p>
    從實驗數據可觀察到三個關鍵現象。首先，<strong>感測器特徵對非直覺機制的關鍵性</strong>：在 Level 3 中，由於角色過中線後左右鍵反轉，第 12 維輸入 <code>inverted</code> 雖提供了狀態訊號，但網路必須同時演化出在 <code>inverted = 1</code> 時反轉輸出邏輯的權重組合，因此直到第 56 代才成功通關，顯示多條件分支行為在單純演化搜尋下具有較高的探索門檻。
  </p>
  <p>
    其次，<strong>環境邊界與探索假設之影響</strong>：在移植 Level 4 時，原始網頁版於邊界判斷存在將座標強制鉗制於 <code>x ≥ 0</code> 的限制，導致角色無法觸發 <code>x &lt; -18</code> 的繞回機制；在 Python 環境修正為允許 Level 4 向左走出畫面後，AI 於第 1 代即有 14/50 個體發現繞回捷徑並穩定收斂至 22/50 通關。
  </p>
  <p>
    最後，<strong>Level 5 的局部最佳解瓶頸</strong>：第 5 關最高適應度停滯於 <code>404.2</code>，原因在於角色躍上會掉落的窄橋（<code>x = 290..410</code>）後，必須在橋梁墜落前立即起跳跨越第二段深淵；然而單純以 <code>max_x</code> 為導向的適應度函數會使族群過早收斂於「向右衝刺並掉落於第二段間隙」的次佳策略。未來可引入 <strong>NEAT（神經網路拓撲與權重演化）</strong>、增加跳躍滯空時間與橋梁掉落狀態作為感測輸入，或採用分階段課程學習（Curriculum Learning）與新奇性搜尋（Novelty Search），以突破詐欺型關卡的局部最佳解限制。
  </p>
</body>
</html>
"""

    Path("paper.html").write_text(html, encoding="utf-8")
    print("Generated paper.html")


if __name__ == "__main__":
    main()
