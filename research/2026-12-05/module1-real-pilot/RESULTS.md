# 模組一：真實音訊第一輪結果

2026-12-05 晚間更新：使用者已完成16筆核對（15個明確A/B、1個tie），見 [人工分析](runs/real_audio_pilot_v1/HUMAN_RATINGS.md)。下文保留pilot初次產生時的工程結果與當時聽測狀態；最新交接見 [PROGRESS](../../../PROGRESS.md)。

2026-12-05。**WAV → 六維接點特徵＋MERT frame → 訓練 → valid 選模 → pilot test** 已實際跑完。這輪的價值是找出資料／特徵的限制；沒有證據顯示 attention 已帶來優勢。

## 做了什麼

- 從 `dataset_A` **官方 TRAIN** 取18個2010s clips，按clip分10/4/4；官方 validation/test 沒有使用。
- 每clip一個段落內接點：自然後續、跳過8個估計拍的後續、偏移半個估計拍的後續，各有 clean／右側溫和限頻兩版，共108筆。後兩者是弱負例，未經人耳確認真的接不好。
- MERT左右各4秒，獨立抽出 `[299,768]` 最後一層frame；節拍特徵另用左右各8秒上下文。cache約92.2MB。
- 四種小模型皆固定seed7、5epochs，以valid配對分數選epoch；另跑MERT距離、六維low logistic、局部波形diagnostic logistic。

**匿名資料只能稱 clip-disjoint**：不同clip可能來自同藝人或同一完整錄音。這輪也沒有真實主歌→副歌邊界、真實年代配對、實際生成接點或人耳標籤。

原始資料及數字：[summary.json](runs/real_audio_pilot_v1/summary.json)、[seams.jsonl](runs/real_audio_pilot_v1/seams.jsonl)、[來源清單](runs/real_audio_pilot_v1/selected_sources.json)。

## 分數怎麼解讀

下表是**符合我們弱標籤排序的比例**，不是人耳準確率。pilot test只有4個clips，每clip2個弱負例×2種製作view，共16次正負比較；這16次不是16首獨立歌曲。機會水準為50%。

| 方法 | pilot test配對正確率 | 判讀 |
|---|---:|---|
| MERT平均向量cosine | 50.00% | 這個小集合上沒有排序增益 |
| 六維low-only logistic | 87.50% | 簡單局部特徵已能配合大部分弱標籤 |
| 局部波形diagnostic logistic | 87.50% | 高分可由很低階訊號取得，仍有資料捷徑風險 |
| MERT＋MLP，66,113參數 | 81.25% | 本輪較attention高，但樣本太少，不能作普遍優劣結論 |
| 參數匹配MLP，130,573參數 | 75.00% | 增加參數沒有明顯幫助 |
| MERT＋cross-attention，133,185參數 | 68.75% | 本輪沒有勝過MLP／簡單特徵 |
| MERT＋MLP，移除low，65,729參數 | 37.50% | 不能據此說MERT無效；少量資料、單seed、短context均有限制 |

所有比較使用相同clips與候選。best epochs依序為MLP1、參數匹配MLP3、attention2、no-low MLP1。沒有用test選epoch，也沒有看到結果後重新挑seed。

## 最重要的發現

### 1. 目前不能把高分當作高層音樂理解

局部波形分類器只用三個量：單sample接點跳變、接點±20ms波形差分能量、±10ms精確零值比例。所有類別經相同淡化：第一個量都為0，第三個量都為2/480。因此它的87.5%排序幾乎完全來自**局部差分能量**。

這不證明它一定在作弊：節奏與音色本來也會影響局部能量。但它表示這個小任務的高分**不需要先證明模型懂和聲或樂句**。目前不足以隔離想研究的能力，也沒有理由直接加大模型。

下一批應在同一anchor內匹配正負例的局部RMS／差分能量，並由人確認哪些候選真的有接續問題。需用新的來源作確認；不要調整這4個已看過結果的test clips後，再當獨立證據。

### 2. attention對不同clip的表現很不穩定

| pilot test clip | 簡單MLP | attention | 局部波形diagnostic |
|---|---:|---:|---:|
| A_202712fc8ed3 | 50% | 100% | 100% |
| A_75873407bb36 | 100% | 0% | 100% |
| A_39c67e6be8a5 | 100% | 100% | 100% |
| A_afdeb040848c | 75% | 75% | 50% |

一個clip就能大幅改變平均分數。這是小型診斷，不作顯著性或泛化主張。完整逐clip數字在 [per_clip_analysis.json](runs/real_audio_pilot_v1/per_clip_analysis.json)。

### 3. 不改拍點的音色處理仍可能改變拍點估計

在本pilot的54個content製作配對中，phase-gap絕對變動平均約0.00130拍、最大約0.02941拍。這些只是估計器輸出的差值。

另外保留一個官方TRAIN的補充控制：A_005851d35e74、12秒接點。相同內容僅限頻，phase-gap估計由約0.0475變成0.2030，BPM比例未變。原始結果見 [phase_sensitivity_control.json](runs/real_audio_pilot_v1/phase_sensitivity_control.json)。這個額外控制不是在pilot test上重新訓練或改參數。

所以 low 特徵不是節奏真值，regularity gate也不是拍點正確率保證。後續要用人工核對拍點或可靠邊界資料測估計器；不能把製作引起的估計偏移誤寫成音樂本身錯拍。

### 4. MERT最後一層確實有執行

為排除套件相容問題，另外用forward hooks檢查：12個encoder layers皆執行一次；載入missing／unexpected／mismatched key均0；回傳tensor與最後一層輸出完全相同。

`hidden_states=None`是目前套件的中間狀態捕捉行為，不能據此說encoder沒跑。本輪最後一層frame可用；第7／12層集合的舊介面仍不能直接沿用。見 [runtime receipt](runs/real_audio_pilot_v1/mert_layer_execution_receipt.json)。

## 已做好的人工核對包

[開啟16組A/B索引](runs/real_audio_pilot_v1/listening_audit/README.md)。含全部4個pilot test clips、24個8秒WAV及空白CSV；每對同一左側，候選左右順序平衡，允許A／B／差不多／無法判斷。沒有填入任何聽眾評分，也沒有宣稱已聽過。

播放用音檔對所有刺激施同一headroom gain約0.926，以避免峰值超限；沒有各首單獨做響度正規化。它只供探索性核對弱標籤，不能冒充正式盲聽結果。

## 接下來實際做哪件事

先讓組員提供一小份**具藝人／原曲身分、真實段落邊界及實際生成候選**的伺服器資料，接同一manifest介面。同時核對這16對弱標籤是否符合人耳；把能被局部波形分類器輕易分開的資料與較難資料分開分析。

取得這些資料後，才值得做正式多seed、困難負例、跨年代與聽測實驗。這輪已證明工程路徑可執行，也暴露出一個比加模型層數更先要解決的資料問題；沒有達到「模型已懂接點自然度」的門檻。

本次runner內部記錄總時間約32.08秒（不含啟動前imports），MERT抽取約12.95秒，126次獨立視窗forward。這只描述本次小批量；不外推正式資料、其他硬體或MusicGen基準的時間。

## 方法與審查

特徵實作依 [librosa0.11 beat_track](https://librosa.org/doc/0.11.0/generated/librosa.beat.beat_track.html)、[onset_strength](https://librosa.org/doc/0.11.0/generated/librosa.onset.onset_strength.html)、[chroma_stft](https://librosa.org/doc/0.11.0/generated/librosa.feature.chroma_stft.html) 的API；門檻與估計方法的選擇列在 [完整假設](implement-stage/ASSUMPTIONS.md)，未借用文件作為我們特徵有效性的證明。

ARIS新鮮reviewer已檢查來源、快取、train-only scaler、valid選模與分數重算；初輪沒有建立新的程式／評估缺陷，找到切分順序與建置狀態的過期文字，已修正。第二輪確認敘述、逐clip數字與24個WAV重建一致，未再找到漏寫假設或過期文字。此為same-family／provisional檢查，不是跨模型獨立驗證或研究有效性背書。
