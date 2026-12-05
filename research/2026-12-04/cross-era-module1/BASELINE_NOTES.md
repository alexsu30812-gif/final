# 模組一：可重現基線與資料控制備註

2026-12-04。以下已查核官方原始碼與文件；**未實際執行 MusicGen、Qwen、訓練或量測顯存**。參數與門檻屬待驗證設計。

## LoopGen 原版與改編版必須分名

官方 `evaluations.py` 載入 `facebook/musicgen-medium`，將完整音訊轉為模型取樣率與聲道，再編碼、呼叫 `compute_predictions`。CE 張量取 `[0,0]`，即第一筆、**第零個 codebook**；從序列中點開始只取 **5 個 token frame** 平均。多檔先平均 seam CE 再取 exp。原碼假定接點在中點，也未使用輸出的有效位置 mask。

因此，改用 small、所有 codebook、較長窗口或 mask，應稱「MusicGen token-NLL 改編基線」，不能稱 LoopGen 重現。若要重現原版，還須固定程式版本、模型、文字條件、接點位置及前處理。

[官方評估原碼](https://raw.githubusercontent.com/gladia-research-group/loopgen/main/evaluations.py)

## 可實作的 small 配方（偽碼）

固定接點前後各 8 秒，**完整拼接後一起**轉換聲道／取樣率；batch=1、空文字條件，關閉訓練與梯度。窗口先固定為接點後 0.5 秒；這是本計畫的選擇，不是論文設定。

```python
m = MusicGen.get_pretrained('facebook/musicgen-small', device='cuda')
m.lm.eval(); m.compression_model.eval()
# wav: 已轉換的 [1, C, samples]，接點位於第 8 秒
with inference_mode(), m.autocast:
    attrs, z = m._prepare_tokens_and_attributes([None], prompt=wav)
    o = m.lm.compute_predictions(z, conditions=attrs)
s, w = round(8*m.frame_rate), round(.5*m.frame_rate)
v = o.mask.clone()
v[..., :s] = False
v[..., s+w:] = False
# CE 預設取平均；先篩有效 logits，避開無效位置的 NaN
H = mean([CE(o.logits[:,q][v[:,q]].float(), z[:,q][v[:,q]])
          for q in range(z.shape[1])])
score = -H                       # 越高越好；PPL = exp(H)
```

實作須檢查每個 codebook 窗口非空。官方 API 已將 logits 對回原 tokens，**不得再次 shift**。固定窗口後再比較候選；不要看到測試結果才挑窗口。預訓練 NLL 也可能反映風格可預測性，不能預設等同人耳自然度。

[MusicGen 載入與編碼 API](https://facebookresearch.github.io/audiocraft/api_docs/audiocraft/models/musicgen.html)；[logits 對齊與 mask API](https://facebookresearch.github.io/audiocraft/api_docs/audiocraft/models/lm.html)

## 小型學習模型與受控資料

可選的較簡單基線：左右各約 8 拍，使用左側拍長的共同時間格、每拍 4 格。輸入正規化 chroma、全頻／低頻 onset、拍點相位與相對拍長；不要各自拉齊兩側，否則會抹去錯拍。四層 32 通道 TCN（kernel 3、dilation 1/2/4/8），池化左右及接點附近後接小 MLP，約萬級參數。這只是提案，未實作，也不保證涵蓋旋律、長程樂句或音質瑕疵；仍須和 MERT＋MLP 比較。

優先採原生調性／BPM 相近、邊界類型匹配的未變形負例。變調／變速若只出現在負例，模型可能辨認處理器痕跡。正負兩類須匹配 renderer、每側參數分布、拼接與短 crossfade；含保護區先處理再裁切。保留未見 renderer 與實際生成失敗測試，合成 AUC 不作主要成功證據。

每組建立「音樂接續好／壞 × 製作一致／不同」四格，正負候選套用相同左右製作參數；做舊僅用溫和、不改拍點音高的處理。可另比較同 anchor 的配對排序 loss；本輪原型實作的是 BCE 加製作版本分數一致性，尚未實作配對排序 loss。先按原始作品／錄音家族分組切分，再產生所有裁切、變形與候選，避免資料洩漏。

## Qwen 資源邊界

官方 Qwen3-Omni BF16 表列 15 秒 Instruct 78.85 GB、Thinking 68.74 GB，**是 video 輸入，不是 audio-only 精確需求**。`disable_talker()` 官方稱約省 10 GB；評審可用 `return_audio=False`。這不證明 24 GB RTX 4090 可執行 30B，也不證明量化後排序不變。先以固定短音訊、batch=1 實測；若改模型，應獨立命名，不宣稱重現另一模型的評審。

[Qwen3-Omni 官方資源與使用說明](https://github.com/QwenLM/Qwen3-Omni/blob/main/README.md)

## 最小驗證與停止條件

先鎖定一組未見歌曲：真實段落交界、未變形困難負例、上述四格控制，以及實際生成候選。分開報告段落內與段落邊界；同曲不相鄰片段若屬重複副歌，應排除或視為未標註，不可全部標成接不好。真實相鄰片段也應切開重接，否則「有沒有拼接」本身會洩漏標籤。

正式聽測讓所有指標比較同一候選對，按來源歌曲群集重抽信賴區間。除了二選一一致率，也量測只改製作造成的分數位移，及 reranking 後的製作洩漏。不能以「洩漏差異不顯著」宣稱沒有洩漏；須預先訂可接受上限。約一百五十對可作規劃起點，並不保證足夠檢定力。

只有在未變形困難接點與實際生成候選仍有提升、製作跳變未系統性懲罰可接受接點時，才繼續擴大訓練。若僅合成負例分得準，先修資料。通過做舊控制仍不能直接宣稱對真實跨年代錄音保持不變。
