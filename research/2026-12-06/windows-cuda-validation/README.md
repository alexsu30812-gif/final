# 模組一：Windows CUDA 快取重跑

2026-12-06。已依 GitHub 最新 main `12f0b71` 的 [HANDOFF](../../../HANDOFF.md) 與 [PROGRESS](../../../PROGRESS.md) 完成第一項：在這台 Windows／NVIDIA 電腦驗證環境並重跑快取 pipeline。

## 已完成

- Python 3.11.18、PyTorch 2.11.0+cu128、NumPy 1.26.4、scikit-learn 1.9.1；GPU 為 RTX 5070 Ti。
- `doctor --device cuda`、CUDA 前向／反向運算、`check --stage model` 與 `pip check` 均通過。model 檢查使用隨機特徵，僅屬工程驗證。
- 108 份快取全部存在且為有限數值；左右 frame 都為 `[299,768]`，low 為 6 維。保留原本 10／4／4 clips 與 60／24／24 筆切分。
- 四種模型各以 seed 7 訓練 5 epochs，全部報告實際裝置 `cuda:0`。整個訓練指令約 **17.20 秒**，含程序啟動／imports，不含下載、環境安裝及 MERT 抽取。
- 既有 MLP checkpoint 在 CPU 與 CUDA 各完成 108 筆推論。新鮮代理依環境交接指令原樣執行 doctor 與 CUDA 推論，沒有修補或改用 CPU。

## 與原始 Mac CPU pilot 比較

下列是符合既有弱標籤的配對率，不是人耳自然度準確率。每種方法 test 只有 4 個 clips、24 筆候選；資料、選模規則及種子沒有改動。

| 模型 | 原始 CPU 配對率 | 本次 CUDA 配對率 | 原始／本次 best epoch |
|---|---:|---:|---:|
| MERT＋MLP（含 low） | 81.25% | 81.25% | 1／1 |
| 參數匹配 MLP（含 low） | 75.00% | 75.00% | 3／3 |
| Cross-attention（含 low） | 68.75% | 68.75% | 2／2 |
| MERT＋MLP（不含 low） | 37.50% | 37.50% | 1／1 |

重新訓練後，四種方法各自與原始 test 分數的最大絕對差異約 `2.98e-7`。既有 checkpoint 的 CPU／CUDA 推論最大差異為 `5.96e-8`，與原始 24 筆已存分數的最大差異也約 `5.96e-8`。配對率與選到的 epoch 一致，但不宣稱浮點數逐 bit 相同。

## 結果位置與重跑

本機新 run 位於 `outputs/gpu_baseline_s7_20261206/`，四個子目錄各有 `checkpoint.pt`、`report.json`、`test_scores.jsonl`。原始 pilot 快取與 checkpoints 保持原樣。完整檢查摘要見 [VALIDATION.json](VALIDATION.json)，安裝版本見 [PACKAGES.txt](PACKAGES.txt)。

在這個工作目錄的 repo 根目錄執行：

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe tools\module1.py doctor --device cuda
.\.venv\Scripts\python.exe tools\module1.py check --stage model
.\.venv\Scripts\python.exe tools\module1.py train-cached --device cuda --system all --epochs 5 --seed 7 --out outputs/gpu_baseline_s7_newrun
```

每次指定新的輸出目錄，程式會拒絕覆蓋既有 run。原始指令與 stdout、環境規格及獨立驗證紀錄，另保存在本機共用工作區的 `../.presentation_build/module1_gpu_20261206/`；環境交接筆記位於本工作目錄的 `.aris/compute/local-windows.md`。

## 下一步需要什麼

接續 PROGRESS 第 2 項，已從本機 Music4All 取得 109,269 筆 metadata 來源索引，並驗證實際音訊的 MERT／low 抽取，見 [資料接入報告](../music4all-data-intake/README.md)。目前仍需核對藝人別名、版本／錄音家族，補完整歌曲／真實段落邊界及生成候選。現有匿名 18 clips 與這次匯入檢查都不作正式泛化證據；已看過的 4 個 test clips 另留作歷史對照。

本次完成跨電腦工程驗證；沒有重做聽測、建立新的人耳標籤，或據此宣稱 attention 優於簡單基準。

資料對接的欄位與現有入口限制，另見 [DATA_READINESS.md](DATA_READINESS.md)。
