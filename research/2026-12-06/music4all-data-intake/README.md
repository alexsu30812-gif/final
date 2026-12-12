# Music4All 本機資料接入

2026-12-06。已找到使用者下載的 `music4all.zip`，完成 metadata 讀取、來源索引與小批音訊／特徵驗證。原始 ZIP 保留在本機 Downloads。

## 已完成的部分

| 項目 | 本次檢查結果 |
|---|---|
| 壓縮檔 | 51,727,515,191 bytes；218,548 個 ZIP entries |
| 音訊／歌詞索引 | 各 109,269 個 ID，彼此沒有缺配 |
| Metadata | 五份表各 109,269 筆；ID 唯一且完整對上音檔 |
| 來源清單 | `sources.jsonl` 109,269 筆，ID 無重複 |
| 藝人名稱 | NFKC／大小寫／空白正規化後 16,265 組；尚未做別名與合作藝人對照 |
| 英文資料 | `id_lang.csv` 中 `en` 為 84,103 筆，沿用資料集標記 |
| 音檔抽查 | 8 個不同藝人名稱的片段全部可完整解碼，各 30 秒、雙聲道；6 個 48 kHz、2 個 44.1 kHz |
| 特徵抽取 | 1 個實際片段轉為 24 kHz 單聲道，左右各 4 秒；MERT 各 `[299,768]`，low 為 6 維，數值皆有限 |

只抽出了五份 metadata 與 8 個音檔。沒有逐一解碼全數 109,269 個音檔，也沒有完成全 ZIP payload 的完整性檢查。

## 資料放在哪裡

在本工作目錄的 `data/local/music4all/`：

```text
metadata/                         五份原始 TSV 表（副檔名仍是 .csv）
sources.jsonl                     全部來源索引，保留原始欄位與未知狀態
artist_name_groups.jsonl           依資料集藝人名稱分組的候選索引
duplicate_spotify_groups.jsonl     3,999 組相同 Spotify ID 的對照
audio_probe/                      8 個原始 MP3，供解碼與人工核對
DATA_AUDIT.json／GROUPING_AUDIT.json 詳細本機檢查紀錄
```

原始 metadata 的欄位：

- `id_information.csv`：id、artist、song、album_name。
- `id_metadata.csv`：id、spotify_id、popularity、release、danceability、energy、key、mode、valence、tempo、duration_ms。
- `id_genres.csv`：id、genres。
- `id_lang.csv`：id、lang。
- `id_tags.csv`：id、tags。

來源索引保留 `artist_name`、`spotify_track_id_metadata`、`release_year_metadata` 等欄位。`split`、`recording_family_id`、原始錄音年代及段落標註都保持未知；沒有補造訓練標籤。這份來源索引要先完成資料準備，再轉成評分器使用的接點 `seams.jsonl`。

資料與音檔放在既有 `.gitignore` 排除的 `data/local/`，研究紀錄與統計另存在本頁及 [INTAKE_CHECKS.json](INTAKE_CHECKS.json)。

## 正式切分前先處理這些問題

**相同 Spotify ID 不一定能直接當作已核實的錄音家族。** metadata 有 3,999 組 ID 重複，共 8,332 筆；其中 3,790 組的曲名文字不同，230 組的藝人名稱文字不同。部分像版本／拼寫差異，也有不同曲名共享 ID 的情形。已輸出逐組對照，供後續核對；沒有自動刪檔、合併作品或指定 train／valid／test。

**年份是資料集的 release 欄位。** 分布包含很早的年份，不能直接當成原始錄音年代；remaster／版本資訊仍需另外確認。metadata 的 `duration_ms` 也不能取代本機 MP3 的實際長度，本次 8 個實際解碼的片段都只有 30 秒。

Music4All 可以提供具藝人名稱、曲風與發行資訊的片段來源；要接原計畫的完整歌曲／真實主歌到副歌交界，仍需另外核對邊界或補完整歌曲資料。ZIP 內也沒有本專案的實際生成候選。

## 本次音訊到特徵的驗證

沿用既有音訊環境 `final/.venv` 與本機 MERT revision `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5`，沒有更動套件。該環境為 Torch 2.7.1+cu128／Transformers 4.47.1，與前一輪 Mac pilot 的 Transformers 5.20.1 不同，因此使用獨立 recipe `music4all_import_mert95m12af_tf447_smoke_v1`，輸出留在 `outputs/music4all_audio_import_probe_20261206/`。

這次只用 12 秒的固定段落內位置確認匯入與抽取，沒有當成已核實段落邊界，也沒有混入原 pilot、訓練或打分。[抽取紀錄](AUDIO_IMPORT_CHECK.json) 保留實際版本與數值。

## 接續工作

已完成 [音檔重複與來源分組稽核](../music4all-identity-audit/README.md)：確認 1,531 組相同 MP3，並建立 16,084 個已知限制分組。相同音檔中有 43 組藝人／曲名皆不同；共享 Spotify ID 的來源仍有 65 組跨組，已輸出待審表。接著核對 metadata 與音訊配對、藝人身分及版本，再按原 [IMPLEMENTATION_PLAN 第 3 節](../../2026-12-04/cross-era-module1/IMPLEMENTATION_PLAN.md) 準備正式來源關係與邊界。完整歌曲／真實邊界及生成候選到齊後，再建立正式切分、困難候選與多 seed 比較。
