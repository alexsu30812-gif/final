# 目前進度｜2026-12-05

目前主線是跨年代sampling計畫的**模組一：接點連續性評分器**。可攜程式、真實音訊pilot、模型及人工核對都已整理，另一台電腦先照 [HANDOFF.md](HANDOFF.md)執行。

## 已完成

| 項目 | 狀態與證據 |
|---|---|
| 研究設計審視 | [MODULE1_REVIEW.md](research/2026-12-04/cross-era-module1/MODULE1_REVIEW.md)，指出年代音色與接續品質的混淆、負例過容易、聽測樣本量限制 |
| 具體實作方案 | [IMPLEMENTATION_PLAN.md](research/2026-12-04/cross-era-module1/IMPLEMENTATION_PLAN.md)，含四格製作控制、強基準、消融及停止條件 |
| 真實音訊pipeline | 官方TRAIN中18個2010s clips，10/4/4，108筆MERT frame＋low；4種小模型已訓練，見[RESULTS.md](research/2026-12-05/module1-real-pilot/RESULTS.md) |
| MERT執行核對 | 12層encoder皆執行，最後一層與回傳tensor相同；未載入缺漏 |
| 使用者人工核對 | 16對已填：15個明確A/B、1個tie；原始CSV保留，沒有補填reason或listener ID |
| 跨電腦入口 | doctor、check、train-cached、score-cached、analyze-ratings；明確裝置選擇與runtime紀錄 |
| 可攜驗證 | 乾淨副本僅用快取即可訓練／推論；108筆可打分、24筆既有分數完全重現；訓練shuffle採專用RNG，避免首次載入依賴改變同seed順序 |

## 人工回饋告訴我們什麼

15個明確選擇都較偏好原始自然接續，1題認為差不多。這支持這批弱標籤的方向，但仍是**一份表單、4個來源clips的探索結果**。

| 既有方法 | 與15個明確人工選擇一致 |
|---|---:|
| low-only／局部波形diagnostic | 各13/15（86.7%） |
| 兩種含low的MLP | 各12/15（80.0%） |
| cross-attention | 11/15（73.3%） |
| MERT平均cosine | 8/15（53.3%） |
| 不含low的MLP | 6/15（40.0%） |

tie排除於一致率分母，沒有當成模型輸贏。詳見 [HUMAN_RATINGS.md](research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_v1/HUMAN_RATINGS.md)。沒有用這份填答重訓／調參，也不能把表中比例當一般自然度準確率。

## 接下來最有價值的工作

1. 先在新電腦驗證環境／裝置、重跑快取pipeline；保留新report。
2. 對接伺服器的來源藝人／錄音家族、完整歌曲段落邊界及實際生成候選。
3. 做局部RMS／差分能量相近的困難候選，加入獨立人工判斷；將節奏／和聲問題和製作差異分開。
4. 在固定來源切分、候選及預算下跑多seed、製作控制／consistency／low消融，再測真實生成候選與reranking。

目前沒有證據支持attention優於簡單基準，也還沒完成正式跨年代、artist-disjoint、生成接點或多聽眾實驗。這些限制在交接文件中保留，避免另一台電腦把pilot當完成的論文結果。

原始跨年代計畫：[Cross_Era_Research_Plan.pdf](Cross_Era_Research_Plan.pdf)。早期11/27提案與程式仍可從repo原本文件追溯。
