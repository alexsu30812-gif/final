# Music4All 音檔重複與來源分組稽核

2026-12-06。接續 [本機接入](../music4all-data-intake/README.md)，處理正式切分前的重複音訊與身分標註問題。本次沒有訓練模型、指定 train／valid／test 或補填藝人／錄音家族 ID。

## 這輪得到什麼

| 檢查 | 結果 |
|---|---:|
| ZIP 音訊索引 | 109,269 筆 |
| CRC32＋原始大小相同的候選 | 1,532 組、3,258 個 MP3 |
| 完整解密讀取並算 SHA-256 | 3,258 個、1,556,537,618 bytes |
| SHA-256 確認完全相同的 MP3 | 1,531 組、3,256 筆 |
| 已知可折疊的重複筆數 | 1,725 筆；原始檔未刪除 |
| 跨不同 Spotify ID 的相同 MP3 | 611 組 |
| 藝人名稱文字不同的相同 MP3 | 207 組 |
| 藝人與曲名文字都不同的相同 MP3 | 43 組，列為優先核對 |
| CRC／大小相同但 SHA-256 不同 | 1 組，沒有合併 |

只折疊已證實的位元組重複後，來源索引剩下 107,544 個暫定音訊單位。這不是「已確認 107,544 個不同錄音」：重新編碼、不同截取位置、remaster 或 cover 仍可能有關聯。

43 組同檔卻同時標了不同藝人與曲名，表示 metadata 與音訊的配對需要核對。例如來源 IwidVA79c7z7SjBJ 與 ssRuTfIXvxK9Aey5 被分別標為 Hard-Fi／Like a Drug 和 Christina Perri／A Thousand Years，兩者完整 MP3 的 SHA-256 相同。本次沒有判定哪個標註正確，也沒有把兩名藝人合併為同一身分。

## 如何確認

先掃描全部音檔的 ZIP 索引，以 CRC32 與解壓後大小找候選，再完整串流解密候選音檔並計算 SHA-256；讀到 EOF 時同時完成 ZIP CRC 檢查。完全相同的檔案必定具有相同 CRC 與大小，因此這個候選篩選涵蓋全索引中可能的「完全相同檔案」。CRC 與大小只用於篩選，沒有用它直接證明相同。

四個 CPU worker 完成候選雜湊約 136.93 秒，未解壓整庫到磁碟。其餘 CRC／大小單例沒有在這輪解密或解碼；不能由此宣稱全 ZIP payload 或所有音檔都正常。

另按 Spotify ID、藝人／曲名文字與 CRC 分層，挑了 26 對、52 個音檔做實際解碼。16 對的 MP3、原採樣率 PCM、24 kHz 單聲道輸入都完全相同；10 對沒有確認相同，不能反推為不同錄音。52 個音檔皆可解碼、數值有限且非靜音，實際長度 29.99995465–30 秒，其中一檔比 30 秒少 2 個原生樣本。

這是刻意挑差異的診斷樣本，不是隨機抽樣，16／26 不能當全庫重複比例。相關係數只保留為波形診斷，沒有用來建立身分或錄音家族。見 [逐對證據](DIAGNOSTIC_PAIRS.json) 與 [解碼量測](DIAGNOSTIC_MEASUREMENTS.json)。

## 正式切分前的防洩漏分組

把「同一個正規化藝人名稱文字」與「已證實完全相同的 MP3」當作不能跨 split 的限制，取連通分組。沒有依未核對的 Spotify ID 自動合併。

```text
109,269 筆來源
    │
    ├─ 同一藝人名稱文字 ────────┐
    └─ 已確認相同的 MP3 位元組 ─┤
                               ↓
                       16,084 個防洩漏分組
                               │
             ┌─────────────────┴──────────────────┐
             ↓                                    ↓
    相同 Spotify ID 對照                   相同音檔的 metadata 差異
    3,999 組，其中 65 組仍跨組              1,508 組，其中 43 組藝人／曲名皆不同
             └─────────────────┬──────────────────┘
                               ↓
                  核對身分／版本，或在正式資料中暫緩使用
                               ↓
                  身分與段落資料齊備後，才建立正式 split
```

109,269 筆都已輸出分組索引；1,531 組已知完全重複檔案及全部相同藝人名稱文字均維持同組，讀回驗證的已知限制違反數為 0。共有 115 個分組連接了多種藝人署名文字；最大的分組有 2,321 筆、58 種名稱 key。這是保守避免跨組的結果，不能把連通分組當作「同一位藝人」或「同一錄音家族」。

同一 Spotify ID 仍跨組的 65 組共 141 筆，已另輸出待審表。正式使用前要核對關係，或連同相關來源妥善隔離／暫緩使用；這 65 組不是其餘所有來源均已核實的證明。沒有精確音檔連結的藝人別名、合作署名及不同編碼錄音仍待查。

相同音檔但藝人或曲名文字不同的 1,508 組，也已輸出逐組清單，43 組雙重衝突排在前面。待審表的 verified IDs、decision、evidence 都留白，review_status 為 unreviewed。

每組 canonical_audio_source_id 只是字典序最小的來源 ID，用於避免重複計數；不代表音質最好、metadata 正確或採用該筆的年代標註。

## 本機輸出

下列檔案位於工作目錄的 `data/local/music4all/`，由既有 gitignore 排除：

```text
exact_byte_audit_20261206/
    hashed_files.jsonl                  3,258 個完整檔案的 SHA-256／大小／CRC 結果
    exact_byte_groups.jsonl             1,531 組已確認相同 MP3
    source_audio_canonical_map.jsonl     109,269 筆暫定去重對照
    SUMMARY.json
leakage_blocks_20261206/
    leakage_blocks.jsonl                16,084 個已知限制分組
    source_leakage_index.jsonl           109,269 筆來源到分組對照，split 仍為 null
    spotify_identity_review_queue.jsonl  3,999 組共享 Spotify ID 的對照
    cross_block_spotify_review.tsv       65 組跨組來源；人工核對欄位留白
    exact_audio_metadata_review.jsonl    1,508 組相同音檔但 metadata 文字不同的來源
    SUMMARY.json
identity_audit_20261206/
    file_measurements.json              52 個實際解碼量測
    pair_results.json                   26 對逐項比較
    SUMMARY.json
```

執行及驗證腳本保存在工作區 `.presentation_build/module1_identity_20261206/`；沒有把密碼寫進程式、命令列、報告或日誌。原始 ZIP 與下載的資料均未刪改。

[CHECKS.json](CHECKS.json) 是本次獨立讀回核對結果，包含索引覆蓋、分組限制、逐對雜湊一致性及本機產物的 SHA-256；[AUDIT_SUMMARIES.json](AUDIT_SUMMARIES.json) 保留三階段原始摘要。讀回核對沒有重新解密全庫。

## 接下來還需要什麼

先核對待審來源的藝人身分、版本及音訊與 metadata 配對，再準備原計畫需要的真實段落邊界與生成候選。Music4All 這批實際解碼來源約為 30 秒片段，不能取代完整歌曲的主歌到副歌標註。原始錄音年代也不能直接以 metadata 的 release 年份代替。

目前 E02 維持 PARTIAL；還不能宣稱正式 artist-disjoint、跨年代或生成接點實驗已完成。後續仍依 [IMPLEMENTATION_PLAN 第 3 節](../../2026-12-04/cross-era-module1/IMPLEMENTATION_PLAN.md) 先固定來源關係，再切資料、建立候選與評估。
