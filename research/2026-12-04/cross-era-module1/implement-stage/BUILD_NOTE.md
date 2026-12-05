# 模組一原型建置紀錄

| Rung | 功能 | 驗收指令（final 內執行） | Tier | Status |
|---|---|---|---|---|
| F0 | JSONL 入口到標記清楚的 smoke artifact | `../hw3/.venv/bin/python research/2026-12-04/cross-era-module1/prototype/seam_scorer.py spine` | MUST | passed |
| F1 | NPZ schema、來源切分、配對指標 | `../hw3/.venv/bin/python research/2026-12-04/cross-era-module1/prototype/check_pipeline.py --stage data` | MUST | passed |
| F2 | 平均 MLP 與 cross-attention，padding 不影響分數 | `../hw3/.venv/bin/python research/2026-12-04/cross-era-module1/prototype/check_pipeline.py --stage model` | MUST | passed |
| F3 | 訓練、valid 選模、test 評估與推論 | `../hw3/.venv/bin/python research/2026-12-04/cross-era-module1/prototype/check_pipeline.py` | MUST | passed |
| F4 | 新鮮審查者檢查未宣告假設 | 讀取原始檔案及本輪檔案清單 | SHOULD | completed, provisional |

## Run record

- F0：exit 0；`runs/f0_smoke/spine_smoke.json`；固定輸出明確標為 placeholder。
- F1：exit 0；驗證 72 個隨機特徵樣本的 schema、跨 split 藝人洩漏拒絕、配對指標方向與平手。
- F2：exit 0；兩種模型均通過額外 padding 不改分數、梯度有限。
- F3：exit 0；`runs/pipeline_20261204_165350_smoke/`；兩種模型各 2 epochs；checkpoint 與推論分數往返一致、scaler 僅來自 train。
- 最新 F1–F3 累積驗收：exit 0；`runs/pipeline_20261204_170334_smoke/`；增加無 label 推論往返，保留隨機輸入方便重跑。
- 真實 MERT 抽取：exit 0；`runs/mert_real_20261204_165632_smoke/receipt.json`；左右各 1 秒，均 `[74,768]`；model load 約 0.73 秒、兩次 forward 共約 0.57 秒（不含前段 imports）。不外推成整個正式資料的速度承諾。
- F4：兩輪完成；第一輪 2 個未宣告 semantic 選擇與 1 個過期文字；已揭露／修正，第二輪為 clean／0。same-family、actual exact model unknown、acceptance provisional。見 raw JSON。
- 修復次數：F0/F1/F2/F3 均為 0。這些驗收只代表工程路徑通過。
- F4 後的測試調整只保留 fixture；由執行者重跑累積套件，不宣稱該調整已經 reviewer 再審。

## Deferred

- 正式逐 frame MERT 快取、邊界標註與受控音訊變換：團隊伺服器原始檔不在此 repo，先固定介面再整合。本機已離線測試最後一層可回傳；不是正式資料快取。
- 接點 token NLL 與音訊模型 judge：不在這台 Mac 下載新模型；原版／改編版須分開命名。
- 正式三種子訓練、人工二選一與 RRI：沒有對應資料與聽測結果。

## Blockers

- 不阻擋本機原型。正式驗證目前缺伺服器的完整音檔、來源藝人與邊界／快取格式。

## 版本處理

這輪不自動把既有未追蹤研究內容加入 Git 提交；限定檔案清單供審查，與原 base commit 分開記錄。

## 本輪實作檔案清單

- `prototype/seam_scorer.py`
- `prototype/check_pipeline.py`
- `prototype/mert_smoke.py`
- `implement-stage/SPEC.md`
- `implement-stage/ASSUMPTIONS.md`
- `implement-stage/BUILD_NOTE.md`

## Live stubs

只有獨立 `spine` 子命令保留 F0 placeholder，內容標成 `placeholder:true`。train／score 路徑沒有固定分數 stub。隨機 fixture 是測試資料，不是真實做舊音訊。
