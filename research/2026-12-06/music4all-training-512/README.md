# Music4All：512 個來源的接點評分器訓練

2026-12-06。已完成四種模型 × 三個 seed × 20 epochs，共 12 份可使用的 checkpoint。512 個實際音訊片段形成 3,072 筆接點；全部權重重載驗證通過。

## 本輪結果

| 模型 | 三 seed 平均 valid | test 配對排序率（平均 ± seed 樣本標準差） |
|---|---:|---:|
| MLP64＋low | 74.61% | 74.35% ± 1.37 pp |
| MLP108＋low | 74.87% | 74.61% ± 2.44 pp |
| Cross-attention64＋low | 78.91% | 76.56% ± 1.41 pp |
| MLP64 不含 low | 55.73% | 58.72% ± 6.70 pp |

| 固定基準 | valid | test |
|---|---:|---:|
| mert_cosine | 51.56% | 55.08% |
| low_only_logistic | 80.47% | 76.95% |
| artifact_only_logistic | 64.06% | 64.06% |

配對排序率是同 anchor／製作版本內，自然接續比弱負例得分高的比例；test 有 64 個來源、128 個 anchor-view 組。seed 標準差只描述重訓差異，不是來源抽樣信賴區間或人耳自然度。

以三個 seed 的平均 valid 排序選出的神經模型家族為 Cross-attention64＋low。範例使用預先固定的 seed7，沒有依 test 挑 seed。權重：

[cross_attention_low_s7/checkpoint.pt](../../../outputs/music4all_training_512_20261206/cross_attention_low_s7/checkpoint.pt)。選擇規則見 [MODEL_SELECTION.json](MODEL_SELECTION.json)。

完整逐 seed／逐負例／製作版本結果見 [NEURAL_DETAILS.json](NEURAL_DETAILS.json)，固定基準見 [BASELINES.json](BASELINES.json)。尚未以這批 test 結果改訓練配方。

本輪神經模型的最高平均 test 排序率仍未超過 low-only 基準。已完成訓練，但目前結果不能支持神經模型優於簡單基準；後續應用同一批實際生成候選與獨立聽測檢查它是否有用。

另以 64 個 held-out 來源做配對 bootstrap，三個 seed 先在各來源內平均，避免把同來源的多個候選當成獨立樣本。結果見 [SOURCE_BOOTSTRAP.json](SOURCE_BOOTSTRAP.json)；這是弱標籤的探索分析，不是人耳品質信賴區間。

## 固定資料與設定

| 項目 | 設定 |
|---|---|
| 來源 | 512 個英文 Music4All 約 30 秒片段，每個已知限制分組只選一個來源 |
| 切分 | 384 train／64 valid／64 test；候選 split 在音訊品質檢查前固定 |
| 接點 | 每個來源一個估計拍點：自然接續、同曲八拍跳接、半拍偏移 |
| 製作變體 | 每類都含 clean 和相同右側 bandlimit，合計 3,072 筆 |
| 特徵 | 凍結 MERT95M，24 kHz，左右獨立四秒，各 [299,768] float16；六維 low |
| 訓練 | 四種小頭，seed 7／17／27，各 20 epochs，batch_groups=32 |
| 優化 | AdamW lr=0.001、weight_decay=0.001；BCE＋0.2 製作一致性項 |
| 選 epoch | 僅用 valid matched pair accuracy；平手取較早 epoch |

抽特徵迴圈約 150.66 秒（不含環境／MERT 載入），快取 2,622,397,289 bytes；12 次訓練與重載共 1283.03 秒。詳見 [CONFIG.json](CONFIG.json)、[PREPARATION.json](PREPARATION.json) 與 [SUMMARY.json](SUMMARY.json)。

已排除 932 個涉及 metadata／音訊衝突、多種藝人署名或跨組 Spotify 疑義的已知分組。品質檢查拒絕 4 個 train 來源，在同一 split 補選，沒有降低門檻；原因見 [REJECTIONS.json](REJECTIONS.json)。

使用明示的 music4all_metadata_groups 政策檢查來源 ID、已知組、藝人名稱文字、MP3 SHA-256、anchor／content 不跨 split。artist_ids 保持 null；分組是已知資料限制，不是已核實真實藝人或錄音家族。原 artist_disjoint 與匿名 pilot 防護保留。

## 輸入、輸出與使用

    ZIP＋來源 metadata／既有分組索引
        ↓ 排除疑義組、固定來源與 split
    MP3 → 解碼／轉 24 kHz → 拍點與 low 檢查
        ↓ 相同接點／製作處理
    左右各四秒 → 凍結 MERT → features/*.npz
        ↓ 四模型 × 三 seed
    valid 選 epoch → checkpoint.pt／report.json／test_scores.jsonl
        ↓ 重載權重
    test_scores_reloaded.jsonl → 核對 ID、筆數與分數

主要產物在 [本機訓練目錄](../../../outputs/music4all_training_512_20261206/)。每個模型／seed 子目錄有 checkpoint.pt、20-epoch report、原測試分數與重載分數；另保留選用 MP3、候選／選用來源、manifest、特徵與兩個 logistic 基準。

可用既有 tools/module1.py score-cached，提供新 checkpoint、相同 recipe 的候選 manifest 與新的輸出檔。不要把這輪 checkpoint 與原 Mac pilot 的特徵混用。

訓練程式：tools/music4all_training.py；測試：tools/test_music4all_training.py。從新音檔準備資料使用既有 final/.venv；快取訓練使用 module1-gpu/.venv。PowerShell 執行時先將 TORCHINDUCTOR_CACHE_DIR 設為本工作樹 .cache/torchinductor，避免使用者環境變數缺失造成預設快取路徑失敗。現有結果目錄拒絕覆寫，重訓需新的準備目錄。

## 核對與限制

9 個防洩漏／來源選樣／產物保護測試通過，既有隨機特徵模型管線檢查通過；獨立程式審視未發現重要或嚴重問題。512 個保存 MP3 的 SHA-256、3,072 個特徵、12 份 checkpoint 與所有重載分數均已核對，見 [CHECKS.json](CHECKS.json)。

首次 AdamW 啟動前遇到 Windows 預設快取使用者路徑錯誤；失敗紀錄保存在訓練目錄 attempt1_environment_failure。指定本次程序的快取位置並通過 CUDA AdamW 更新檢查後，沿用原特徵完成訓練；沒有重新安裝環境或更動特徵。

這輪訓練的是接點評分器，供後續候選排序使用。自然接續與受控跳接是弱標籤，部分跳接可能仍然合理；局部 RMS／差分能量匹配情形另見 [DIFFICULTY_DIAGNOSTIC.json](DIFFICULTY_DIAGNOSTIC.json)。

資料以 2010s release metadata 為主，test 沒有 1960s／1980s 的來源；release 也不是核實的原始錄音年代。見 [SOURCE_DISTRIBUTION.json](SOURCE_DISTRIBUTION.json)。目前結果適用片段內接點，完整歌曲段落邊界、不同編碼／截取位置的同一錄音、真實藝人／家族身分、生成候選與獨立聽測仍待驗證。

另以現有 tools/module1.py score-cached 入口獨立執行 CUDA 推論，384 筆 ID／分數與訓練輸出完全一致，見 [INFERENCE_CHECK.json](INFERENCE_CHECK.json)。全部選用來源也逐一對上原始分組索引與凍結計畫，見 [SOURCE_MAPPING_CHECK.json](SOURCE_MAPPING_CHECK.json)。訓練程式版本見 [SOURCE_CODE.json](SOURCE_CODE.json)。
