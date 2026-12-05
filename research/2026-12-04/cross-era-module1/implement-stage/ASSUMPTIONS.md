# Assumption Ledger — Module 1

ASK mode: never。以下決策在相依程式之前記錄；來源均為本輪執行者預設，並非使用者已確認的實驗結論。

| ID | 未由需求決定的事項 | 本輪選擇 | Class | Source |
|---|---|---|---|---|
| A-001 | 這輪做到什麼程度 | 做快取特徵訓練原型與實驗計畫，不替看不到的伺服器宣稱已完成正式模型 | semantic | default |
| A-002 | 自動標籤代表什麼 | 同曲相鄰=弱正例，受控破壞／配對=弱負例；分數不是自然度機率或 MOS | semantic | default |
| A-003 | 資料切分單位 | 先按藝人切分；所有 source_ids、artist_ids、anchor_id、content_id 跨 split 均不得重複，跨歌負例的兩側都必須屬於同 split | semantic | default |
| A-004 | 能否沿用 HW1 的資料和特徵 | 本機權重可供離線測試；匿名 dataset_A 不當正式藝人切分資料；整段 pooled 特徵不能充當 frame 特徵 | semantic | default |
| A-005 | 製作改變的監督方式 | 原接點與做舊版本同標籤；同一 content_id 的變體加一致性 loss；其真實聽感仍須人工抽查，不能保證處理不影響連續性 | semantic | default |
| A-006 | 模型和 loss | 凍結 MERT；平均池化 MLP 對照，雙向 cross-attention 小模型；BCE + 可關閉的一致性 MSE，無年代輔助頭 | semantic | default |
| A-007 | 指標與樣本匹配 | AUROC 越高越好；分種類 AUC 的正例只取同 anchor_id、production_view、boundary_type、domain 者；另算這些匹配組內正負分數勝率，平手算 0.5 | semantic | default |
| A-008 | 怎麼選模型 | 僅以 valid 匹配配對正確率選 epoch，test 不參與選擇；無可比較 valid 配對就停止並報錯 | semantic | default |
| A-009 | 哪些輸出可視為成果 | synthetic_smoke 的 AUC／模型檔只是工程測試，不能引用為有效性、新穎性或人耳證據 | semantic | default |
| A-010 | 快取介面 | 一接點一 NPZ；JSONL 路徑相對清單目錄；時間長度可變，維度跨樣本固定；low 固定六維，均值標準差只從 train 估計 | interface | default |
| A-011 | 執行規模 | 預設 CPU；執行小型 synthetic smoke，加一個有明確標記的離線真實音訊特徵抽取 smoke；不啟動既有生成模型；正式 seeds=3、正式資料量需另實測時間 | interface | sweep |
| A-012 | 刪除實驗與超參數 | 可關閉 low 分支及一致性 loss；所有比較須同一資料／候選集合；預設 width=64、2 層 cross-attention、AdamW lr=0.001，只是可反轉的起點 | semantic | default |
| A-013 | 位置編碼及 MERT 層 | 以接點為零、frame index / 75 為秒；不獨立對齊兩側節拍以免消除錯位；原型用本機可回傳的最後一層，禁止混合不同快取 recipe | semantic | default |
| A-014 | 真實音訊 smoke 的地位 | 只抽 dataset_A train 一個人工指定接點，無真實段落標註或藝人身分；不加入正式 train/test，不能當自然度結果 | semantic | default |
| A-015 | 訓練中的變體權重 | 每 content_id 一組，每組 BCE 先平均變體再平均組；一致性是組內 sigmoid 分數的 variance，只有單一變體時為零 | semantic | default |
| A-016 | 新候選沒有弱標籤 | score 入口允許省略 label；不算評估指標，不用 dummy label 參與訓練 | interface | default |
| A-017 | 不同特徵版本能否混用 | 每行宣告 feature_recipe，整份清單只能一種，score 時必須等於 checkpoint 的 recipe 與維度；不能以相同 768 維就認定相同特徵 | interface | default |
| A-018 | 評估聚合權重 | 分種類 AUROC 將匹配後的樣本合併，仍包含跨 anchor 比較，只作診斷；matched_pair_accuracy 先平均每匹配組內全部正負配對，再平均同 anchor 的組，最後等權平均 anchor；無配對組省略。valid 選模也用此 macro 指標 | semantic | sweep |
| A-019 | normalization 是否和 BCE 一樣按 content 平衡 | 否；frame mean/std 等權計入所有 train cache 的每一 frame（左右及各製作變體），low 統計等權計入每行；較長片段或更多變體會影響 scaler。正式比較固定變體數／時間範圍，不能把此當 content-balanced normalization | semantic | sweep |

## 備註

- A-005：不強迫所有「製作差異」一律無害。獨立響度跳動、破音等仍屬瑕疵；先只對已抽查安全的頻譜／聲場處理使用同標籤一致性。這是目標定義，需在聽測中確認。
- A-007：來源 metadata 只能檢查宣告是否一致，不能證明藝人身分或實際音訊內容正確；正式資料要保留版本／母帶／原曲關係。
- A-010：低層六維依序為 rms_jump_db、centroid_delta_norm、flux_at_seam、onset_phase_gap、bpm_log_ratio、chroma_cosine_distance；原型只讀已算好的值，不假裝已有音訊前處理。
