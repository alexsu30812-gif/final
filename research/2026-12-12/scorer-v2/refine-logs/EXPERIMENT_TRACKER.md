# 實驗進度表

狀態：完成；不跑 ＝ 條件不成立；TODO ＝ 還沒做。時間都是 2026-12-12。

| Run | 階段 | 目的 | 系統 / 變體 | 資料 | 指標 | 優先 | 狀態 | 備註 |
|---|---|---|---|---|---|---|---|---|
| R001 | M0 | 程式 | identity_blind.py：對照列、EQ、校準、決策、鎖定、評估 | 無 | 無 | 必跑 | 完成 | |
| R002 | M0 | 健全性 | EQ 函數、決策規則 | 合成訊號、假 logits | 鏡像、零相位、音量 | 必跑 | 完成 | 只用 CPU，全部通過 |
| R003 | M0 | 健全性 | v1 checkpoint 經新程式重算 | valid 快取 frames | 和 v1 既有輸出一致 | 必跑 | 完成 | 9 個 head 的 valid 指標到小數 4 位都相同；test logits 最大差 1.5e-5 |
| R004 | M1 | 建立資料 | partner_moved / key / tempo / off / toward / away | valid、test anchor，clean | 嘗試和保留數；音量差 ≤ 0.5 dB | 必跑 | 完成 | valid 120、test 245 個 anchor；音量差只報告不剔除（RUN_NOTES 1） |
| R005 | M2 | 主要方法 | v2 刪除模型，3 head × 3 seed | train / valid | valid logits | 必跑 | 完成 | |
| R006 | M2 | 校準 | v2、v1-recal 用 R_cal | valid | z-score 參數 | 必跑 | 完成 | |
| R007 | M3 | 決策 | V1、V2、V3 | valid | 成對勝率、每種得失 | 必跑 | 完成 | 三項都沒過 → 不採用 v2，v1 繼續當主要評分器 |
| R008 | M3b | 升級 | F2 + 成對 softplus | train / valid（clean + aged） | 同 R007 | 視條件 | 不跑 | 只在 V2、V3 過且 V1 沒過時才跑 |
| R009 | M4 | 鎖定 | SHA-256：模型、程式、decision.json | 無 | 無 | 必跑 | 完成 | 07:27:32，540 個檔案 |
| R010 | M5 | C1 | v2、v1-recal、凍結 v1 | 合成 test | C1a–C1d、描述 | 必跑 | 完成 | 只算一次（07:29） |
| R011 | M5 | C2 | 同上 | 真實批次 384 個 take、512 個 EQ 檔 | C2a、C2b、描述、算圖檢查 | 必跑 | 完成 | 只算一次（07:29） |
| R014 | 事後 | 敏感度 | 以 partner 為單位的 bootstrap；三種錯誤一起重抽；音量特徵固定在對照 | 合成 test、512 個 EQ 檔 | 同 C1、C2b | 檢查時發現問題後補做 | 完成 | 結論都不變（RUN_NOTES 9–12） |
| R015 | 事後 | 驗證 | 新訓練程式不刪任何資料 | train / valid | 和 v1 的訓練紀錄一致 | 驗證 | 完成 | joint_mlp 完全一樣；attention head 的差異和同程式重跑的差異一樣大（≤ .004） |
| R016 | ARIS | 審查 | Codex 第 3 輪重跑（方法、程式、結果、下一步） | 審查資料夾 | 分數、問題清單 | 必跑 | 沒有結果 | 11:16 送出，11:18:59 又碰到額度上限（REVIEW_UNAVAILABLE），沒有重試 |
| R012 | M6 | 聽測 | E-v2 登記（A2 由你決定） | 96 題 | 無 | 必跑 | TODO | 12/15 前，正式作答之前 |
| R013 | M6 | 文件 | PROGRESS.md、團隊文件 | 無 | 無 | 必跑 | TODO | 結果出來後 |
