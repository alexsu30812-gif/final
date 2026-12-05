# 換電腦：從這裡執行模組一

目前可直接重跑的是接點評分器pilot：18個clips、108筆frame＋low快取、4個小模型及16對人工填答。先看 [目前進度](PROGRESS.md)，再依下列步驟建立環境。

## Windows＋NVIDIA GPU

在 PowerShell 執行；不用啟動虛擬環境，也不用把這台Mac的`.venv`搬過去。

```powershell
git clone https://github.com/alexsu30812-gif/final.git
cd final
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements/module1-core.txt
.\.venv\Scripts\python.exe tools/module1.py doctor --device cuda
.\.venv\Scripts\python.exe tools/module1.py check --stage model
.\.venv\Scripts\python.exe tools/module1.py train-cached --device cuda --system all --epochs 5 --seed 7 --out outputs/gpu_baseline_s7
```

PyTorch指令依 [官方2.11.0 Linux／Windows安裝表](https://pytorch.org/get-started/previous-versions/#v2110)，選CUDA12.8。若驅動／硬體不相容，依[官方安裝頁](https://pytorch.org/get-started/locally/)選合適版本，再跑doctor確認。`nvidia-smi`可查實際GPU與VRAM；32GB系統RAM不代表32GB顯示記憶體。

doctor應顯示`cuda_available: true`與GPU名稱；明確指定`--device cuda`時，沒有可用CUDA就報錯，不會偷偷切CPU。`--device auto`則依序選CUDA、MPS、CPU。這次只在Mac驗證CPU路徑，另一台的CUDA速度／相容性要由doctor與實際run確認。

## Linux／Mac或先用CPU

Python3.11建立環境後安裝相應Torch。Linux／Windows CPU可用官方CPU wheel；Mac使用一般wheel。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
# Mac:
.venv/bin/python -m pip install torch==2.11.0
# Linux CPU可改用：
# .venv/bin/python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements/module1-core.txt
.venv/bin/python tools/module1.py doctor --device auto
.venv/bin/python tools/module1.py train-cached --device cpu --system all --epochs 5 --out outputs/cpu_baseline_s7
```

Windows CPU使用前節的`.venv\Scripts\python.exe`，把Torch index改為`https://download.pytorch.org/whl/cpu`，訓練選`--device cpu`。

## 哪些東西已經可直接用

- `tools/module1.py`：從任意工作目錄呼叫都能找到repo內的預設資料。
- `research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_v1/seams.jsonl`及`features/`：108筆真實特徵，可直接訓練；這條路徑不需原始dataset_A或MERT權重。
- 同run的4個模型資料夾：`checkpoint.pt`、`report.json`、`test_scores.jsonl`。
- `listening_audit/`：24個WAV、16筆已填評分及對應key；聽檔不需另外找歌曲。
- [人工填答分析](research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_v1/HUMAN_RATINGS.md)：由原始CSV與既有scores重算，tie另列。

輸出目錄要使用新名稱；程式拒絕覆蓋既有run。新report會記錄Torch版本、要求／實際裝置及CUDA版本。不同硬體或kernel可能有數值差異，不承諾所有分數逐bit相同。

已用乾淨程式副本驗證CPU快取訓練／推論：108筆可打分，24筆既有test分數完全一致；修正依賴冷啟動的全域RNG干擾後，同seed新程序的epoch1參數也與原checkpoint完全一致。檢查摘要見 [TRANSFER_CHECKS.json](TRANSFER_CHECKS.json)。

重新分析填答（不需要Torch／音訊依賴）：

```bash
python tools/module1.py analyze-ratings
```

使用既有checkpoint為108筆cache打分：

```bash
python tools/module1.py score-cached --device auto --checkpoint research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_v1/mean_mlp_low/checkpoint.pt --out outputs/saved_model_scores.jsonl
```

## 從新的WAV開始時才需要

安裝`requirements/module1-audio.txt`，另備dataset_A根目錄與本機MERT模型。模型是`m-a-p/MERT-v1-95M`，本次使用revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`；抽取器採離線`local_files_only=True`，不會自行下載。最後一層已驗證，這套環境沒有回傳中間hidden states。

```bash
python -m pip install -r requirements/module1-audio.txt
python research/2026-12-04/cross-era-module1/prototype/check_audio_features.py
python research/2026-12-04/cross-era-module1/prototype/run_real_pilot.py --manifest external_data/dataset_A/manifest.csv --model external_models/MERT-v1-95M --device cuda --out outputs/new_audio_pilot
```

`--prepare-only`仍會抽取MERT並計算診斷，只跳過小模型訓練。CPU音訊特徵處理與GPU MERT／小頭訓練是分開的，不代表每一步都在GPU。

若要重建聽測包，用明確音檔根目錄和新輸出路徑，避免覆蓋已填CSV：

```bash
python research/2026-12-05/module1-real-pilot/build_audit_pack.py --run research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_v1 --audio-root external_data/dataset_A --out outputs/new_listening_audit
```

## 研究接續重點

本次是單一評分者、4個test clips的探索核對。下一步要補具藝人／錄音家族身分的正式資料、真實段落交界和生成候選；建立局部波形統計也難以分開、但人能判斷的接點，再測是否需要學習式模型。既有test已看過結果，不再拿來當新改版的獨立確認集。
