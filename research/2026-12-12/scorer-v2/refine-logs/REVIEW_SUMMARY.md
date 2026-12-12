# 審查摘要（ARIS research-refine，Codex 跨模型審查）

- **問題：** Module 1 的接點評分器 v1 和 Module 3 衝突。v1 學到的是「是不是同一個錄音」，所以在 8 個版本裡偏好聽起來像 B 的那個，也就是 Module 3 算成年代外洩的方向；兩段都是別首錄音時，它又不看和聲。
- **最初的要求：** 「想一下我跟module 3衝突的地方 改一下我的評分方式做出最適合我們題目的評分器」，用 ARIS。
- **日期：** 2026-12-12
- **輪數：** 3 / 5。第 3 輪沒有完成；11:16 重跑（3b）也沒有完成。
- **最後分數：** 7.85 / 10（第 2 輪）
- **最後結論：** REVISE（第 2 輪）。第 3 輪和 3b 都是 REVIEW_UNAVAILABLE。

## Problem Anchor（三輪都用同一段，原文）

- Bottom-line problem: Module 1 must rank candidate new parts A (8 seeds per seam) by how well they join an old chorus B, for a
  project in which every seam joins two different recordings (generated modern R&B A, original 1980-1999 B), and in which the team
  defines success as: A joins B musically (beat grid, tempo, key/harmony, phrase position, no gaps or level jumps) while A keeps
  its modern production (Module 3: production RRI <= 0, era shift ~ 0) and does not copy B.
- Must-solve bottleneck: the frozen scorer v1 was trained to separate a recording's own continuation from other recordings, so it
  measures "same recording / same band" more than musical fit. Between two other recordings it ignores harmony (harmony test .53,
  chroma alone .80); on the real batch it prefers takes that sound like B (within-seam rho with Module 3's LTAS RRI +.22; v1 picks
  more B-like than the other takes in 27/32 seams; own-style takes beat modern ones in 27/29 beat-passing seams). Best-of-N with
  v1 therefore pulls toward the era leak that Module 3 penalizes, and blind to the harmony that both modules want.
- Non-goals: training or changing the generator; predicting era; replacing Module 3's leak measures; judging overall audio
  quality or lyrics; detecting copying of B (left to Module 3's harmony RRI near 1); using any human answer for design, tuning or
  model selection.
- Constraints: one 16 GB GPU; today 2026-12-12; team code freeze 12/13; Module 1 results by 12/14; listening answers 12/15-12/19;
  report 12/22. Frozen MERT-v1-95M layer-4 frames already cached for all v1 training rows; heads train in under a minute; a new
  MERT build of 8 seams x 1,152 anchors takes about 5 min and 6 GB (47 GB free). Music4All audio local only; English songs only;
  no human labels available for training.
- Success condition: a scorer that, on held-out synthetic data and on the real batch, (1) prefers the musically fitting join when
  both candidates are other recordings, (2) keeps v1's detection of beat, tempo, key, phase, gap, level and fade faults, and (3) no
  longer prefers takes that sound like B; frozen before any formal listening answer, with no human answer used.

後來的提案改掉了其中兩個說法：
- 挑選結果的比較基準改成「在通過拍點規則的版本裡隨機挑」。
- 「harmony RRI 接近 1」不再當成抄襲偵測。

## 每輪的處理

| 輪 | 審查者的主要意見 | 這輪的修改 | 解決了嗎 | 剩下的風險 |
|---|---|---|---|---|
| 1（gpt-6-astra，ultra） | 診斷成立，但原因講得太滿：v1 的挑選比隨機多偏向 B 的部分，有一些來自拍點規則（5.48 對 4.91）。應先試只刪資料的模型。F2 的錯誤方向、增益和老化要定清楚。要用成對勝率和配對區間。「CI 含 0」不能證明中性。聽測用 Option A。 | 改成先做刪除模型，F2 降為備案。加入「內容不變、只改 EQ」的反事實檢查。全部改用成對勝率。中性要預先定等價區間。聽測用 Option A。 | 部分 | 決策規則可能採用錯誤偵測變差的模型；v1 和 v2 的校準方式不同。 |
| 2（gpt-6.2-astra，high，見下方說明） | V2（保留錯誤偵測）必須是必過條件，樣本少時的規則要先定。只有在 V1 失敗時才升級成 F2。v1、v2 校準不同會改變 head 權重。EQ 反事實的算圖細節要定死。挑選比較的分母要分清楚。用詞要和統計界線一致。 | V1、V2、V3 都必過，並依樣本數定下限。只在「V2、V3 過、V1 沒過」時升級。v1、v2 用同一組驗證列校準（v1-recal）。訓練只算驗證集。EQ 算圖規則和每對的檢查都寫死。拿掉音高因子。分母寫成 32 / 28 / 26。 | 是，但沒有經過複審 | 第 3 輪沒有審到這些修改。 |
| 3（指定 gpt-6-astra，ultra） | 沒有結果：工作區達到花費上限，Codex 讀了檔案後就停了。 | 沒有修改 | 不適用 | `round-2-refinement.md` 沒有審查分數。 |
| 3b（11:16 重跑，指定 gpt-6-astra，ultra；方法、程式、結果、下一步） | 沒有結果：額度重置後約 3 分鐘又達到上限（11:18:59）。只留下一句「正在檢查程式是否支持這個決策」。 | 沒有修改 | 不適用 | 程式和結果只有我自己的檢查（RUN_NOTES 9–13）。 |

**第 2 輪的模型：** `codex exec resume` 沒有沿用第 1 輪的模型和推理強度，實際跑的是 gpt-6.2-astra / high。第 3 輪改成明確指定。

## 方法怎麼演變

- **更具體：** 從「改成成對訓練、加別首錄音的錯誤樣本」變成「只刪兩種資料列，其他都不變」。決策規則、校準、算圖規則都寫成可直接執行的條件。
- **主要貢獻更集中：** 只問一件事：教評分器去拒絕別首錄音，會怎麼妨礙它排序「兩個不同錄音之間的接點」。
- **去掉的複雜度：**
  - F2 和成對 loss 降為只在特定失敗時才用的備案。
  - 拿掉真實批次反事實的音高因子。
  - 拿掉「過最多關的就採用」的退路。
  - 拿掉多個音色 RRI 的平均。
- **現代技術：** 沿用凍結的 MERT。三輪審查都認為問題在監督訊號，不需要新的大模型。
- **沒有偏離題目：** 第 1、2 輪的 drift 都是 NONE。

## 最後狀態

- **Anchor：** 保留
- **焦點：** 集中
- **現代性：** 刻意保守。凍結的音樂基礎模型已經夠用，問題出在監督訊號。
- **最強的部分：**
  - 介入只有一個資料列篩選，所以能直接歸因。
  - 每個主張只綁定它自己的比較。
  - 決策規則只看合成資料的驗證集，不看任何人的作答。
  - 失敗時有明確的退路：v1 照常使用，v2 當作探索性結果報告。
- **剩下的弱點：**
  1. `round-2-refinement.md` 的修改沒有經過審查者複審。
  2. 最核心的假設還沒驗證：在同一個錄音裡學到的錯誤偵測，能不能用在兩個不同錄音之間（V1、C1a、C1b）。
  3. C2b 只測音色平衡（EQ）。樂器、歌手、律動造成的「像 B」沒有被測到。
  4. 合成的「別首錄音」對照只對齊拍子相位，沒有對齊小節或樂句。
  5. 驗證集每種 d_* 只有 42–43 組，一兩次翻轉就可能踩到門檻。
- **為什麼還是往下做實驗計畫：** 依 research-refine-pipeline 的規則，REVISE 時只要剩下的弱點都有記錄，而且計畫中的實驗會處理到，就可以繼續。
  - 第 1 點：修改本身都是規格。第 2 輪對每一項都給了具體做法，這一版照做了。
  - 第 2、3、5 點：都是實驗要量出來的結果。V1/C1 量轉移能力，C2b 量音色敏感度，V2 會公布每組的得失。
  - 第 4 點：只要不主張小節或樂句對齊就不構成問題；提案已經寫明不主張。
