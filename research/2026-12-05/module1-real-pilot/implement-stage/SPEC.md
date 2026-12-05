# 真實音訊 pilot 規格

2026-12-05。沿用 ARIS research-implement-feature；effort=balanced、ask=never、assurance=draft。

目標：補上從 WAV 抽 MERT frame 與六維 low 特徵的路徑，在少量真實音訊上訓練／評估既有接點原型。這是 clip-only 工程 pilot，不是正式 artist-disjoint 或人耳研究。

輸入：既有 dataset_A 官方 TRAIN、既有本機 MERT 權重，無新下載。只取 2010s，目標 18 clips，內部分成 10/4/4。所有衍生版本跟 clip 走。

輸出：帶來源及處理參數的 JSONL、真實 frame+low NPZ、兩種小模型／低層診斷的結果、reject log 與執行時間。原型正式 artist-disjoint 預設不放寬；匿名 pilot 需要明確 split policy。

成功命令（final 執行）：

```bash
../hw3/.venv/bin/python research/2026-12-04/cross-era-module1/prototype/run_real_pilot.py --manifest ../dataset_A/manifest.csv --model ../hw1/cache/MERT-v1-95M --out research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_v1
```

Base commit：9592c12349da48f6884ed24b95c81abe6b55624a。前次原型與研究內容尚未提交，另依限定檔案清單檢查。

範圍：不碰官方 validation/test、不偽造藝人、不跑 MIDI-SAG、不用付費資源、不下載模型、不冒稱人工聽過或有正式自然度分數。
