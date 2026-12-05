# 接點評分器原型

這是 **cache → 訓練 → valid 選模 → test 評估 → 新候選打分** 的工程原型。沒有正式研究訓練權重；`runs/*_smoke` 的隨機特徵模型不能用來替歌曲挑候選。前處理、正式資料及聽測安排見 [實作計畫](../IMPLEMENTATION_PLAN.md)。

## 2026-12-05 真實音訊pilot

新增 `audio_features.py`、`check_audio_features.py`、`run_real_pilot.py`。已對18個官方TRAIN clips產生108筆frame＋low快取並訓練4種小模型；結果見 [RESULTS.md](../../../2026-12-05/module1-real-pilot/RESULTS.md)。

正式預設 `artist_disjoint` 仍拒絕未知藝人。匿名pilot需明示 `--split-policy clip_only_pilot`，每行 `evidence=real_audio_pilot`、`artist_ids=[null,null]`；不會假裝完成artist-disjoint。已知來源／藝人跨split仍拒絕，score依checkpoint policy核對。這些pilot權重尚不能作正式自然度評分器。

```bash
python prototype/seam_scorer.py audit --manifest /path/to/pilot/seams.jsonl --split-policy clip_only_pilot
```

## 執行驗收

在 `final/` 目錄執行。既有 HW3 Python 環境可用，無須安裝或下載新模型：

```bash
../hw3/.venv/bin/python research/2026-12-04/cross-era-module1/prototype/check_pipeline.py
```

會建立新的 `runs/pipeline_<time>_smoke/`。測試包含資料 schema、藝人洩漏拒絕、配對指標方向／平手、兩種模型的 padding 不變性與有限梯度、train-only scaler、checkpoint 重載、無 label 候選推論。隨機資料由 seed73 產生，模型訓練 seed7；它們不是音樂效能結果。

最低依賴是 `numpy`、`torch`、`scikit-learn`；離線真實音訊測試另需 `soundfile`、`transformers` 與本機 MERT 權重。不對既有虛擬環境升降套件。MERT remote-code 檔是先前下載的本機程式；兩個 `from_pretrained` 都使用 `local_files_only=True`。

## 訓練資料格式

每接點一個 NPZ：

```python
np.savez('example.npz',
         left=left_frames,     # float [T_left,D]，按真實時間排列，不先平均
         right=right_frames,   # float [T_right,D]，D 必須相同
         low=low_features)     # float [6]，順序見 seam_scorer.LOW_NAMES
```

不支援用零補「無法估計」的 low 特徵；先在資料端排除並記錄缺失。正式 MERT recipe 的名義 frame rate 是 75 Hz，位置編碼也依此；若有降採樣或其他層，不能只改名字就直接使用本原型位置規則。

JSONL 每行範例：

```json
{"id":"b001_positive_right_aged","split":"train","source_ids":["song01","song01"],"artist_ids":["artist01","artist01"],"anchor_id":"song01_t42","content_id":"song01_t42_true_next","production_view":"right_aged","boundary_type":"boundary","domain":"real","kind":"natural_boundary","label":1,"features":"features/b001.npz","evidence":"real_cached","feature_recipe":"mert95m_last_24k_75hz_separate_sides_low6_v1"}
```

- `split` 只接受 `train/valid/test`。跨歌負例的 `source_ids`／`artist_ids` 依左、右順序各填一個，兩側都必須已在該 split；別填假藝人 ID 來繞過檢查。
- `anchor_id` 固定左片段、原接點及邊界／domain。同一 anchor 的合理後續與錯誤後續才可配對評分。
- `content_id` 固定未改製作的兩側內容與裁切；所有製作版本同 ID，但每個 `production_view` 只能一筆。換成錯接內容就換 content ID。
- `production_view` 分類名稱不會證明兩筆使用相同處理參數；資料端另外保留參數與 renderer，確保同組正負例完全匹配。本原型不驗證實際波形或參數相等。
- `boundary_type` 為 `boundary/interior`，`domain` 可用 `real/generated/mixed`；依實際情況固定定義。
- `kind` 記錄弱負例類別，例如 `same_song_jump`、`cross_song_matched_native`、`phase_offset`；所有 cross-song 不一定真的難聽，仍需人工抽查。
- `features` 相對 JSONL 所在目錄，亦可用絕對路徑。D、low 順序與 `feature_recipe` 全資料一致，scoring 時也須等於 checkpoint。
- `evidence` 為 `real_cached` 或 `synthetic_smoke`。若含任何 synthetic，訓練報告標成 `pipeline_validation`。

建議保留額外欄位：左右原始秒數範圍、錄音家族／版本、轉場類型、拍點／調性估計與信心、製作處理參數。讀取器保留這些欄位，但不會自動驗證其正確性。

## 接上正式快取

以下只使用已實作的入口。`seams.jsonl` 是資料端需先做好的檔案；`run_*` 目的資料夾必須不存在，以免覆蓋實驗：

```bash
python prototype/seam_scorer.py audit --manifest seams.jsonl
python prototype/seam_scorer.py train --manifest seams.jsonl --out run_mlp_s7 --architecture mean_mlp --seed 7
python prototype/seam_scorer.py train --manifest seams.jsonl --out run_mlp_capacity_s7 --architecture mean_mlp --width 108 --seed 7
python prototype/seam_scorer.py train --manifest seams.jsonl --out run_cross_s7 --architecture cross_attention --seed 7
```

上述相對命令以本模組目錄為工作目錄，`python` 指既有可用虛擬環境。`--no-low` 關閉 low，`--invariance-weight 0` 關閉一致性 loss；`--epochs` 控制次數，`--device cuda` 可在團隊 GPU 使用。原型預設 CPU，沒有啟動背景工作。

每個 run 有 `checkpoint.pt`、`report.json`、`test_scores.jsonl`。report 的歷程只含 valid；best epoch 按 valid 的 macro matched pair accuracy 選擇，平手保留較早 epoch。載入 best checkpoint 後才計算 test。不要反覆用 test 挑架構／seed。

新候選格式相同，可省略 `label`：

```bash
python prototype/seam_scorer.py score --checkpoint run_cross_s7/checkpoint.pt --manifest candidates.jsonl --out candidate_scores.jsonl
```

score 僅輸出分數，沒有假 label 或人耳評估。與訓練來源重複的候選可以推論，但不能當 held-out 測試；來源身分仍要在正式評估程序中查核。

## 真實音訊離線測試

在 `final/` 執行：

```bash
../hw3/.venv/bin/python research/2026-12-04/cross-era-module1/prototype/mert_smoke.py --model ../hw1/cache/MERT-v1-95M --audio ../dataset_A/audio/A_005851d35e74.wav --seam 15 --seconds 1
```

這只寫 `frames_only_smoke.npz` 和 receipt，**沒有 low 六維、沒有可用藝人／真實段落標籤**，因此刻意不直接餵入訓練。採最後一層 frame；本次套件沒有回傳中間 hidden states，尚未修正其他層抽取。

## 還缺什麼

本機pilot已有原生裁切配對、beat代理估計與六維low抽取器。正式資料的AIO／藝人／錄音家族整合、完整困難負例產生、MusicGen NLL runner、音訊judge、RRI與正式聽測分析仍待完成。`spine` 子命令則特意保留 F0 固定輸出，檔名及內容都標示 smoke／placeholder，與真正 train/score 分離。
