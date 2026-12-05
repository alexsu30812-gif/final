# Assumption Ledger — real-audio pilot

ASK mode: never。繼承 12/04 原型的既有定義，本表記錄本次相依實作之前的新增決策。

| ID | 未決事項 | 選擇 | Class | Source |
|---|---|---|---|---|
| P-001 | 匿名資料如何切分 | 只選官方 TRAIN 的 2010s clips，固定 seed13 選候選；先以固定有效性gate準備每clip的6個變體，取得18clips後依clip固定train/valid/test=10/4/4，再抽MERT與訓練。同clip的所有變體跟同一split。不同 clips 可能是同藝人或同錄音，僅稱 clip-disjoint，順序與P-016相同 | semantic | sweep |
| P-002 | 藝人未知是否阻擋工程測試 | 額外明示 `clip_only_pilot` policy；artist_ids=[null,null]，evidence=real_audio_pilot。正式預設仍要求真實宣告的藝人 ID。未知藝人不補假 ID | semantic | default |
| P-003 | 正負例 | 左接點取近12秒的估計拍點；自然後續為弱正例；同 clip 向後跳8拍的後續、偏移半拍的後續為弱負例。這些可能音樂上仍合理，不當人耳真值 | semantic | default |
| P-004 | 邊界與時間範圍 | 無段落標註，全部標 interior；MERT 左右各4秒，節拍估計左右各8秒原生上下文。不稱完成段落交界實驗 | semantic | default |
| P-005 | 製作變體 | clean 與右側溫和bandlimit，固定4階4500Hz Butterworth零相位濾波與原訊號各半、按全clip RMS匹配；同參數施於正負例，不改tempo/pitch。未有人耳確認無害 | semantic | default |
| P-006 | 拼接器 | 所有標籤相同：左右各25ms半cosine淡至／由零，無重疊，保留原時間長度；量測click/silence-only特徵並以train-only logistic baseline診斷，不能假定捷徑已消除 | semantic | default |
| P-007 | 節拍與缺值 | librosa0.11 beat_track，至少4拍、median period在0.28–1.2秒、MAD/median≤0.12；這只是regularity gate不是正確率保證。任一類／製作變體無法估計就整anchor排除，絕不補0 | semantic | default |
| P-008 | 特徵精確定義 | STFT n_fft=1024/hop=256；RMS/centroid各200ms；flux為跨接點相鄰center=False Hann frame的L1正規化幅度正向差；phase為8秒上下文beat grid外推循環距離；BPM log ratio不折疊；chroma各一拍平均功率STFT固定tuning=0 | semantic | default |
| P-009 | 真實特徵與層 | 使用MERT最後一層、24k、各側獨立4秒、名義75Hz。實際PCM處理後才抽frame；feature_recipe與12/04 frame-only smoke分開 | interface | default |
| P-010 | 模型與比較 | mean MLP width64與參數匹配width108含low、cross-attention width64含low、mean MLP width64 no-low；固定seed7、5epochs、train scaler、valid選epoch。另以MERT距離及low／artifact-only logistic診斷；只比較流程，不據此宣稱attention優勢 | semantic | default |
| P-011 | 選資料失敗 | 最多掃60個官方TRAIN的2010s候選；若無法得到各split最低4個有效clips，停止且報reject原因，不臨時放寬gate。收集到18個可完整抽取的clips才啟動預定訓練 | semantic | default |
| P-012 | 輸出與成本 | CPU兩個torch threads、離線權重、float16 frame cache；不寫外部應用。結果明示real_audio_pilot並保留來源CSV範圍、處理recipe、選用clips、拒絕原因與總秒數 | interface | default |
| P-013 | 重複與波形有效性 | 接受24k、finite、足夠8秒context的mono合併波形；若原生正例與gap後續的raw波形cosine≥0.98，整clip拒絕，減少完全相同循環；不宣稱已排除音樂上可接受的弱負例 | semantic | default |
| P-014 | pilot標籤比例與診斷 | 每anchor 1正+2弱負，各2製作view，故正例比例1/3；group BCE不另改權重。diagnostic logistic用train-only StandardScaler、C=1、class_weight=balanced、seed7，無test調參 | semantic | default |
| P-015 | BPM的定義 | bpm=60/median(diff(beat_times))，librosa回傳tempo另存；不做half/double修正。phase用同一median period。門檻是規則性而非正確性檢定 | semantic | default |
| P-016 | 來源有效性篩選與切分順序 | 固定候選順序，先依預定特徵有效性gate挑出18clips，再固定10/4/4清單，接著抽MERT與訓練；gate不看任何模型成績或人耳label，所有衍生配對都在同clip | semantic | default |
| P-017 | 人工核對包 | 輸出全部4個pilot test clips、2種製作view、2種弱負例，共16組A/B；seed31平衡左右順序，評分欄位留白。WAV保留32bit float；如有超限只用所有刺激共用的headroom gain，不做各首個別正規化。這是待核對弱標籤，不是已完成聽測 | semantic | default |

P-017 在產生核對包之前新增；選擇查看test per-clip排序是pilot探索分析，並非新的預註冊假設。不得把這4個已看過結果的clips拿來宣稱後續改版的獨立確認效果。

正式論文資料／來源／邊界仍缺，不以這次pilot代替。BPM、phase、chroma是估計或代理量，不能把數值當成節拍／和弦真值。
