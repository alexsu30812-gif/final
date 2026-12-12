# 正式資料對接前的檢查

2026-12-06。GPU 快取重跑完成；此頁接續 PROGRESS 第 2 項。

## 已找到的本機資料與尚缺項目

已找到 Downloads 的 `music4all.zip`，五份 metadata 已讀取，建立了 109,269 筆來源索引與 16,265 組藝人名稱候選；8 個音檔可解碼，單一片段的 MERT／low 抽取也已通過。檔案位於本工作目錄 `data/local/music4all/`，詳見 [Music4All 接入紀錄](../music4all-data-intake/README.md)。

目前需要核對的是藝人別名、版本／錄音家族與真實段落邊界。相同 Spotify ID 有 3,999 組，且常有曲名或藝人名稱文字差異，不能直接視為已核實家族。抽查音檔都是 30 秒片段；ZIP 沒有完整歌曲段落標註及本專案的生成候選。已看過結果的 4 個 pilot test clips 仍不作新確認集。

重複音訊已另做 [完整候選檔案 SHA-256 核對](../music4all-identity-audit/README.md)：1,531 組相同 MP3 維持同組，109,269 筆來源對應到 16,084 個已知限制分組，尚未指定 split。43 組相同音檔的藝人／曲名皆衝突，另有 65 組共享 Spotify ID 的來源仍跨組，均已輸出待審清單；分組不能取代正式藝人或錄音家族身分。

## 收到資料後依既有方案核對

| 資料 | 最少內容 | 用途 |
|---|---|---|
| sources 清單 | 錄音 ID、藝人 ID、作品／錄音家族、版本／remaster、相對音檔位置、年代、domain | 先分來源與藝人，再建立接點；cover、重複錄音與衍生種子跟同一來源走 |
| 邊界標註 | 歌曲 ID、段落名稱、起訖秒數、人工核對狀態；可附拍點／BPM／調性及估計方法 | 區分真實段落邊界與段落內接點，不能把估計邊界直接當真值 |
| 生成候選 | 固定左上下文、每個右候選的音檔／區間、來源身分、生成器版本、種子、參數 | 建立實際生成接點與後續 reranking，維持同一 anchor／候選預算 |
| 人工判斷 | 實際填答、對應 pair_id、A/B/tie/uncertain；保留來源與未填欄位 | 不補造聽眾、偏好或理由；評估用的資料不混入訓練／調參 |

原型接收的是帶特徵的 `seams.jsonl`，每列必需 `id`、`split`、`source_ids`、`artist_ids`、`anchor_id`、`content_id`、`production_view`、`boundary_type`、`domain`、`kind`、`features`、`evidence`、`feature_recipe`；訓練另需 `label`。`source_ids` 與 `artist_ids` 依左／右順序各兩個。NPZ 需有左右 `[T,D]` frame 和六維 `low`，同一次實驗保持相同 feature recipe。

作品／錄音家族要由 sources 清單與 split 準備階段核對。目前 audit 只檢查宣告的 source／artist／anchor／content ID 是否跨 split，不能自動辨認 remaster 或匿名歌手。資料欄位寫了 ID，不等於身分已核實。

## 現有入口的限制

- `train-cached` 沿用匿名 pilot 的 `clip_only_pilot` 政策，適用於本輪硬體驗證。
- `run_real_pilot.py` 固定篩選官方 TRAIN 的 2010s，輸出 `artist_ids=[null,null]` 和 `boundary_type=interior`；直接重跑不會變成正式 artist-disjoint／真實段落邊界資料。
- 正式資料的藝人身分與來源關係未確認前，不改 `evidence`、不填假藝人 ID，也不放寬正式 audit。
- 已檢查正式預設會拒絕現有匿名 pilot，錯誤為 `real_audio_pilot requires explicit clip_only_pilot policy`；這是預期的保護條件。

取得實際資料後，先按 [IMPLEMENTATION_PLAN 第 3 節](../../2026-12-04/cross-era-module1/IMPLEMENTATION_PLAN.md) 做來源分組與小批人工抽查，再決定資料欄位的確切轉接方式；保留原本的對照方法及正式停止條件。
