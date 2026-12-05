# 模組一：實作交接

2026-12-05 更新：[真實音訊pilot結果](../../2026-12-05/module1-real-pilot/RESULTS.md)已完成。WAV→frame＋low→四模型訓練已接通；單seed／4個test clips的結果顯示需要先處理弱標籤與低階訊號風險。正式藝人／段落／生成候選／人耳研究仍未完成。

以下是12/04階段的規劃與歷史狀態。

先讀 [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)：資料怎麼做、訓練什麼、強基準／消融怎麼比、聽測與停止條件。

- [原審視](MODULE1_REVIEW.md)：這輪沒有改原文；實作計畫另修正樣本數與 isotonic 的細節。
- [可執行原型與格式](prototype/README.md)：MERT frame cache → 小模型 → valid 選模 → test／無標籤候選分數。
- [基準查核](BASELINE_NOTES.md)：LoopGen 原版與 MusicGen 改編版、Qwen 資源限制。
- [實驗清單](EXPERIMENT_TRACKER.md)：已完成的工程檢查、尚未執行的正式實驗分開列。
- [完整假設](implement-stage/ASSUMPTIONS.md)與 [建置紀錄](implement-stage/BUILD_NOTE.md)。

最新累積驗收：[CHECKS.json](runs/pipeline_20261204_170334_smoke/CHECKS.json)。真實離線抽取：[receipt.json](runs/mert_real_20261204_165632_smoke/receipt.json)。

**已完成：**隨機特徵的訓練／推論管線與驗收；真實 train WAV 的離線最後一層 MERT frame 抽取。**未完成：**伺服器正式資料整合、完整低層特徵、音樂品質訓練／消融、強基準實測、人耳與 reranking 實驗。沒有正式可用的評分權重。

ARIS 假設審查做兩輪，最終 0 個未宣告項；same-family／provisional，並非對研究效果的認證。
