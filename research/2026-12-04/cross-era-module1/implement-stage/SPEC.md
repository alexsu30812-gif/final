# 模組一原型規格

日期：2026-12-04。ARIS `research-implement-feature`；effort=balanced、ask=never、assurance=draft。

目標：依 `../MODULE1_REVIEW.md`，把接點評分器落成可檢查的特徵快取介面、訓練／評估原型與伺服器實驗計畫。先證明管線可執行，不宣稱音樂效果或人耳一致性。

輸入：JSONL 接點清單與每筆 NPZ（`left[T,D]`、`right[T,D]`、`low[6]`）；保留來源、藝人、邊界、負例種類、製作變體等 metadata。所有候選來源在切分後配對。

輸出：`prototype/` 程式、`runs/*_smoke/` 管線驗證紀錄、模型 checkpoint、逐接點分數、按負例分類的 AUROC／受控配對正確率；另有 `../IMPLEMENTATION_PLAN.md` 與執行清單。

成功指令（由 final 執行）：

```bash
../hw3/.venv/bin/python research/2026-12-04/cross-era-module1/prototype/check_pipeline.py
```

Base commit：`9592c12349da48f6884ed24b95c81abe6b55624a`。

範圍：不改組員伺服器程式、不下載新模型、不啟動正式訓練、不改原計畫或原審視。MusicGen 與 Omni judge 先給可核對的實作規格；聽測及 RRI 仍需團隊資料。這一輪的隨機特徵測試沒有音樂研究意義。
