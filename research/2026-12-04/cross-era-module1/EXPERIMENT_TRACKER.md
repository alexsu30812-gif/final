# 模組一實驗清單

2026-12-04，於2026-12-05補充：真實音訊clip-only pilot已完成，見 [RESULTS.md](../../2026-12-05/module1-real-pilot/RESULTS.md)。正式artist-disjoint／生成接點／人耳實驗尚未開始。

| ID | 目的 | 系統／資料 | 狀態 | 判斷或下一步 |
|---|---|---|---|---|
| E00 | 管線驗收 | 72 筆隨機 frame，MLP／attention 各 2 epochs | DONE: engineering only | 不引用 AUC 作研究結論 |
| E01 | 真實音訊離線 frame | dataset_A train 一首，接點各 1 秒 | DONE: extraction only | `[74,768]`；不是正式訓練 cache |
| E02 | 資料整理與四格抽查 | 來源藝人／家族、真實邊界、未變形困難接點與製作變體 | TODO | 必須在正式訓練前完成 |
| E03 | 小樣本真實 overfit／效能量測 | 真實 cache／low 與弱標籤 | PILOT PARTIAL | 18clips/108筆已跑；約32秒、92.2MB cache。未聲稱已達overfit或正式泛化 |
| E04 | 強基準 feasibility | MusicGen NLL 原版或清楚命名改編版 | TODO | 固定版本、mask／窗口與算分方向 |
| E05 | 簡單學習基準 | mean MLP width64 與 width108；3 seeds | PILOT PARTIAL | 已跑單seed clip-only；正式3seed仍待資料 |
| E06 | 主模型 | cross-attention width64 + consistency；3 seeds | PILOT PARTIAL | 單seed pilot沒有勝過MLP，先處理資料／弱標籤問題 |
| E07 | 必要消融 | 關閉受控變體／consistency／low，每次只改一項 | TODO | 資料量與訓練預算匹配 |
| E08 | 聽測 pilot | 約 20 對未見 B 候選 | TODO | 檢查一致性、歧義與樣本量 |
| E09 | 人耳與 reranking | held-out B、同對多指標、獨立 RRI／保留檢查 | TODO | 依 B 群集 CI；只在證據足夠時宣稱優於基準 |
| E10 | 音訊 judge | 資源許可的小批實測 | OPTIONAL | 資源／模型變動記錄，不能聲稱未跑的對照已完成 |

完整方法與停止條件在 [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)。這份表不是排程器，TODO 不會自動執行。
