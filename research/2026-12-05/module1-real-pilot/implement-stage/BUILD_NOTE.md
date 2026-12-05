# Real-audio pilot build

| Rung | 功能 | 驗收 | Tier | Status |
|---|---|---|---|---|
| P0 | 保持原型累積套件通過 | `check_pipeline.py` | MUST | passed |
| P1 | 真實波形→六維low與artifact診斷 | `check_audio_features.py` | MUST | passed |
| P2 | 匿名clip-only policy；正式預設仍拒絕未知藝人 | 增補policy regression checks | MUST | passed |
| P3 | WAV→frame+low→train/valid/test→報告 | `run_real_pilot.py`及manifest audit | MUST | passed |
| P4 | 新鮮審查者檢查假設與真實結果可否支持敘述 | 讀原始code、ledger與receipt | SHOULD | completed, provisional |

## Run record

- 修改前累積檢查exit0：`pipeline_20261205_034619_smoke`。
- 修改後累積檢查exit0：`pipeline_20261205_035028_smoke`；新增正式預設拒絕匿名pilot、pilot仍拒絕source跨split。
- `check_audio_features.py` exit0：8項物理／估計／缺值檢查。
- 真實run exit0：`runs/real_audio_pilot_v1`；18clips、108筆、frame `[299,768]`、4種模型各5epochs、總時間32.08秒（runner內部，不含前段imports）。
- 本次18個接受、0個reject；10/4/4來自官方TRAIN，未用官方validation/test。
- 新鮮審查者獨立重算4模型scores／scalers／best epoch及診斷數字，未建立新的程式缺陷；找到2項過期文件文字，已修正。
- 第二輪完成：0未宣告假設、0過期文字、0已建立缺陷；另核對24個WAV重建、16對左右平衡、空白評分、per-clip數字與控制結果。same-family／runtime exact model unknown、provisional，並非研究有效性認證。
- 額外runtime probe：12個MERT layers皆執行、最後一層與回傳tensor完全相同，loading key異常數0；receipt已存run。
- 額外控制：限頻後phase估計敏感的例子已保存，無人耳真值。
- 人工核對包產生exit0：16pairs、24WAV、4clips、評分0；所有播放刺激共享gain0.9260065。
- 模型與特徵驗收指令皆exit0；最終檔案驗收第一次誤用缺少soundfile的系統Python，切回既有HW3環境後通過。沒有在看test後調整門檻／重新挑seed。

## Deferred

正式artist-disjoint資料、段落交界、MusicGen NLL、Omni、人耳、RRI與正式消融。

## Live stubs

本次不建立固定分數stub；保留12/04獨立spine smoke。

## 審查檔案範圍

修改：`prototype/seam_scorer.py`、`prototype/check_pipeline.py`。
新增：`prototype/audio_features.py`、`prototype/check_audio_features.py`、`prototype/run_real_pilot.py`、本日實作規格／假設／結果，以及`build_audit_pack.py`。
所有prototype路徑相對`research/2026-12-04/cross-era-module1/`。不改本機模型source檔、不提交／上傳GitHub、不觸及MIDI-SAG。
