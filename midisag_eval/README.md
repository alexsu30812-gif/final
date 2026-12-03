# MIDI-SAG 在實驗中的效果評估

這個實驗測 MIDI-SAG 在我們流程中的效果：用 A 的風格唱 B 的副歌，再寫成整首歌。比較時只改副歌的伴奏來源，副歌人聲、A 的描述、cover 設定和種子都固定。A、B 的性別可以不同。

| 代號 | 副歌的伴奏 | 之後做 ACE-Step cover |
| --- | --- | --- |
| R | B 的原伴奏 | 否，當真實錄音的參考 |
| M | MIDI-SAG（A 風格的配器提示，和弦與 S 組相同） | 否 |
| R＋C | B 的原伴奏 | 是 |
| M＋C | MIDI-SAG | 是 |
| S＋C | 程式依同一份和弦合成的簡單伴奏 | 是 |

S＋C 用來確認 MIDI-SAG 的貢獻：如果它和 M＋C 差不多，代表有用的只是和弦，不是 MIDI-SAG 的編曲。

第一階段用華語 R&B 女聲的描述試跑。第二階段起，A 是周杰倫 2001–2005 年的抒情 R&B（男聲），B 仍是〈約定〉的女聲副歌。量過他的音域後，副歌降 7 個半音，從 E 大調改成 A 大調。R 組把原伴奏降調，M、S 組的伴奏直接在 A 大調生成，三組配同一個男聲，男聲的做法由 2a 選定。

## 第一階段（11 月 29 日）：26.2 秒試跑

- **素材：**〈約定〉副歌前半（樂譜 78.0–104.2 秒），使用現成的兩版：R 是原伴奏，M 是 MIDI-SAG 生成的 R&B 伴奏，兩版的人聲、音量和淡入淡出都相同（[yueding_ab.py](../midi_sag/yueding_ab.py)）。
- **生成：**ACE-Step 1.5 turbo cover，強度 1.0，`cover_noise_strength` 0.3／0.4／0.5，種子 42、43。caption 寫華語 R&B 女聲，沒有用 reference_audio。
- **量測：**用 RoFormer 分出人聲，再用 RMVPE 抽音高，比對樂譜每個音中段的音高；Paraformer 算歌詞錯誤率；BTC 辨識伴奏和弦；WavLM-SV 量聲音相似度；MERT 量編曲相似度。

**更正（11 月 30 日）：**原本的歌詞錯誤率是把整段人聲一次交給 Paraformer。它的輸入太長時會整句漏掉，所以數字偏高，例如原錄音從 20.5% 變成 0%。這一頁所有的歌詞錯誤率都已重量：先在樂譜的休止處切成 15 秒以內的段落再辨識（[measure.py](measure.py)）。這段歌詞共 44 個字，錯一個字就是 2.3%，所以單一數字約有 ±5% 的誤差。

### 先發現的問題：預設的 cover 不唱歌

`cover_noise_strength` 為 0 時，cover 會從純雜訊開始生成。用原伴奏版當來源，6 版全部是純伴奏；MIDI-SAG 版也只唱出約 27% 的音。下表從這個設定出發，每次只改一項，原伴奏版、種子 42 各跑一版：

| 改了什麼 | 唱出的音 | 音高正確 | 歌詞錯誤率 | 和 B 歌手的聲音相似度 |
| --- | --- | --- | --- | --- |
| 不改（`cover`，強度 1.0，noise 0） | 0% | 0% | 89% | — |
| caption 改成貼近原曲 | 52% | 15% | 68% | 0.83 |
| 歌詞拿掉段落標籤 | 0% | 0% | 95% | — |
| noise 0.2 | 81% | 54% | 32% | 0.90 |
| noise 0.4 | 100% | 81% | 18% | 0.95 |
| `cover-nofsq` | 98% | 85% | 2% | 0.97 |
| `cover-nofsq`，強度 0.5 | 52% | 10% | 61% | 0.88 |
| text2music，不給來源 | 0% | 0% | 95% | — |

沒有語言模型輔助時，這個 turbo 模型的歌聲主要來自來源音訊本身，所以 cover 要從加了雜訊的來源開始生成。另外，第一次跑時腳本沒有指定 cover 的任務指令，修正後結果仍然一樣，所以指令不是不唱的原因。

### 結果（每組 2 個種子的平均）

| 組 | 唱出的音 | 音高正確 | 歌詞錯誤率 | 和弦（大小三和弦／七和弦） | 和 B 歌手的聲音相似度 | 編曲像 R | 編曲像 M |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R（原錄音） | 100% | 87.5% | 0.0% | 92%／82% | 0.996 | 1.000 | 0.966 |
| M（MIDI-SAG，未 cover） | 100% | 89.6% | 4.5% | 84%／66% | 0.997 | 0.966 | 1.000 |
| R＋C，noise 0.3 | 98% | 74.0% | 22.7% | 80%／52% | 0.941 | 0.962 | 0.961 |
| R＋C，noise 0.4 | 100% | 86.5% | 14.8% | 85%／70% | 0.950 | 0.974 | 0.963 |
| R＋C，noise 0.5 | 98% | 84.3% | 5.7% | 89%／72% | 0.960 | 0.985 | 0.968 |
| M＋C，noise 0.3 | 87% | 59.3% | 17.1% | 80%／65% | 0.938 | 0.930 | 0.963 |
| M＋C，noise 0.4 | 92% | 70.8% | 12.5% | 84%／68% | 0.959 | 0.936 | 0.974 |
| M＋C，noise 0.5 | 97% | 86.5% | 1.1% | 86%／68% | 0.976 | 0.949 | 0.988 |

- **cover 重新生成聲音，但保留來源的編曲和旋律。**每版成品的編曲都最接近自己的來源。原伴奏版 cover 之後沒有往 R&B（M 版）靠近，所以在這組設定下，要讓編曲變成 A 的風格，只能靠來源本身，也就是 MIDI-SAG。這點還要靠試聽確認。
- **noise 較低時，MIDI-SAG 版比較保不住旋律。**noise 0.3–0.4 時，MIDI-SAG 版的音高正確率是 59–71%，原伴奏版是 74–87%；到 0.5 兩者相近，分別是 87% 和 84%。歌詞錯誤率兩版差不多：0.3 時是 17% 和 23%，0.4 時是 13% 和 15%。
- **聲音改變不多。**cover 後和 B 歌手的相似度在 0.94–0.98；另一位女聲（SoulX 女聲）和 B 歌手是 0.95。WavLM 對同性別的聲音分辨力低，要靠試聽判斷。
- **MIDI-SAG 伴奏照和弦的程度：**大小三和弦 84%、七和弦 66%。原伴奏是 92% 和 82%，但比對用的人工和弦就是從原伴奏估出來的，對原伴奏有利。
- **樣本很少。**每組只有 2 個種子、48 個音，差距小於 5 個百分點時不要下結論。

試聽（種子 42）：[R 原錄音](../outputs/midisag_eval/stage1/listen/source_R_original_backing.mp3) · [M 原始](../outputs/midisag_eval/stage1/listen/source_M_midisag_backing.mp3) · [R＋C noise 0.4](../outputs/midisag_eval/stage1/listen/R_cover_noise040_seed42.mp3) · [R＋C noise 0.5](../outputs/midisag_eval/stage1/listen/R_cover_noise050_seed42.mp3) · [M＋C noise 0.4](../outputs/midisag_eval/stage1/listen/M_cover_noise040_seed42.mp3) · [M＋C noise 0.5](../outputs/midisag_eval/stage1/listen/M_cover_noise050_seed42.mp3)

逐版數據在 `outputs/midisag_eval/stage1/measure.json`。noise 為 0 的兩輪留在 `stage1_wrong_instruction`、`stage1_noise0`，診斷在 `stage1_diagnose`。

### 取 0.4 和 0.5 的中間

試聽的判斷是 0.5 和原錄音差不多，0.4 有些音會抖，但部分變化可以接受，所以再試兩者之間的等級。

turbo 模型只有 8 個時間步，`cover_noise_strength` 會被歸到最近的一步。預設的 shift 3 排程裡，0.3、0.4、0.5 分別從 t = 0.75、0.643、0.5 開始，剩 4、3、2 步。直接設 0.45 會歸到 t = 0.5，結果和 0.5 完全相同。shift 2 也是 turbo 訓練時用的排程，其中 t = 0.545 落在兩者之間，所以中間版用 shift 2、noise 0.45（剩 3 步），其他設定和上面相同（[stage1_mid.json](stage1_mid.json)）。

| 組 | 唱出的音 | 音高正確 | 歌詞錯誤率 | 和弦（大小三和弦／七和弦） | 和 B 歌手的聲音相似度 | 編曲像 R | 編曲像 M |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R＋C，中間 | 98% | 84.3% | 10.2% | 89%／72% | 0.960 | 0.980 | 0.967 |
| M＋C，中間 | 97% | 85.4% | 3.4% | 84%／68% | 0.974 | 0.948 | 0.986 |

音高和聲音相似度都接近 0.5。歌詞錯誤率在原伴奏版介於 0.4 和 0.5 之間，MIDI-SAG 版則接近 0.5。和同種子的 0.5 版逐樣本相減，差異只比訊號本身低 11–16 dB，所以確實是不同的成品。

試聽：[R＋C 中間，種子 42](../outputs/midisag_eval/stage1_mid/listen/R_cover_noise045_shift2_seed42.mp3) · [種子 43](../outputs/midisag_eval/stage1_mid/listen/R_cover_noise045_shift2_seed43.mp3) · [M＋C 中間，種子 42](../outputs/midisag_eval/stage1_mid/listen/M_cover_noise045_shift2_seed42.mp3) · [種子 43](../outputs/midisag_eval/stage1_mid/listen/M_cover_noise045_shift2_seed43.mp3)

之後的 cover 都用這個中間等級。

## 第二階段 2a（11 月 29 日）：A 改成周杰倫，選男聲的做法

### A 的資料

- **錄音：**〈七里香〉〈擱淺〉〈開不了口〉〈黑色毛衣〉〈晴天〉〈一路向北〉，用 iTunes 官方的 30 秒試聽片段，不是整首歌，只留在本機（[fetch_singer_a.py](fetch_singer_a.py)）。結果整理在 [a_profile.json](a_profile.json)。
- **音域：**分離人聲後量到他多半唱在 F3–F4，中位數 B3（[profile_a.py](profile_a.py)）。〈約定〉副歌依時值加權的中位數是 F#4，降 7 個半音後對上 B3，副歌變成 C#3–F#4。
- **描述文字：**ACE-Step 的語言模型從試聽片段反推的描述完全不對，把這六首說成龐克、藍調搖滾、希臘流行和銅管樂，只有速度和 Beat This! 一致（[caption_a.py](caption_a.py)）。所以描述文字依他的配器和唱法手寫。
- **SoulX-Singer 的聲音提示：**他咬字含糊，自動辨識常出錯。5–13 秒的樂句裡，只有兩句的 Paraformer 和 Whisper 辨識結果完全相同，取其中〈一路向北〉的一句，長 11.5 秒（[pick_prompt_a.py](pick_prompt_a.py)）。

### 四種男聲做法

四種都配降 7 個半音的原伴奏（[build_2a.py](build_2a.py)），再用中間雜訊等級、手寫的描述，加上〈擱淺〉當參考音訊做 cover（[stage2a.json](stage2a.json)）。

| 做法 | 人聲怎麼來 |
| --- | --- |
| V1a | Rubber Band 把原唱降調，保留共振峰 |
| V1b | 同上，但共振峰跟著降，聲道聽起來變大 |
| V2 | SoulX-Singer 用周杰倫的提示，照原唱的時間和音高曲線重唱 |
| V3 | 同上，提示換成 SoulX 附的男聲範例 |

| 組 | 唱出的音 | 音高正確 | 歌詞錯誤率 | 和周杰倫的聲音相似度 | 和 B 歌手的聲音相似度 |
| --- | --- | --- | --- | --- | --- |
| V1a 來源 | 98% | 87.5% | 2.3% | 0.827 | 0.967 |
| V1a＋C | 100% | 87.5% | 11.3% | 0.834 | 0.952 |
| V1b 來源 | 98% | 87.5% | 2.3% | 0.466 | 0.286 |
| V1b＋C | 98% | 87.5% | 25.0% | 0.824 | 0.582 |
| V2 來源 | 100% | 85.4% | 0.0% | 0.964 | 0.802 |
| V2＋C | 100% | 85.4% | 5.7% | 0.960 | 0.800 |
| V3 來源 | 100% | 89.6% | 0.0% | 0.928 | 0.852 |
| V3＋C | 98% | 82.2% | 3.4% | 0.943 | 0.842 |

cover 的數字是 2 個種子的平均。聲音相似度的基準如下：周杰倫的六首中，每首和其他五首的相似度是 0.93–0.98，平均 0.96；SoulX 附的男聲是 0.92，SoulX 女聲 0.83，B 歌手 0.79。

- **V2 最像周杰倫：**0.96 落在他自己歌曲之間的範圍。提示取自〈一路向北〉，把這首從基準拿掉後，V2＋C 仍是 0.955–0.957。音高和歌詞也保得住。
- **試聽的判斷不同：**V2 聽起來還可以，但沒有很像周杰倫。WavLM 的 0.96 和耳朵有落差，它對男聲之間的分辨力有限，所以像不像 A 最後要靠盲聽。2b 採用 V2。
- **cover 幾乎不換聲音：**V1a 是降調的女聲，cover 後仍最像 B 歌手（0.95）；V2 cover 後仍像周杰倫。所以聲音要在來源就換好；在中間雜訊等級，描述文字和參考音訊都改不了是誰在唱。
- **V1b 的聲音誰都不像：**來源和每個人的相似度只有 0.29–0.47，cover 後變得比較自然，但歌詞最不清楚，錯誤率 25%，其他做法是 3–11%。
- **V3 的歌詞其實沒問題：**更正前以為它的種子 43 後半段唱得含糊，那是辨識漏句；重量後兩個種子是 2% 和 5%。
- **編曲還看不出差別：**和周杰倫原曲的 MERT 相似度都在 0.88–0.91，因為伴奏仍是〈約定〉的原伴奏。MIDI-SAG 的比較在 2b。
- **降調沒有弄亂和聲：**和弦照降調後的人工和弦比對，大小三和弦 89–93%，和第一階段相同。

試聽（種子 42）：[V1a 來源](../outputs/midisag_eval/stage2a/listen/source_V1a_rubberband_formants.mp3) · [V1a＋C](../outputs/midisag_eval/stage2a/listen/V1a_cover_seed42.mp3) · [V1b 來源](../outputs/midisag_eval/stage2a/listen/source_V1b_rubberband_shifted.mp3) · [V1b＋C](../outputs/midisag_eval/stage2a/listen/V1b_cover_seed42.mp3) · [V2 來源](../outputs/midisag_eval/stage2a/listen/source_V2_soulx_jaychou_prompt.mp3) · [V2＋C](../outputs/midisag_eval/stage2a/listen/V2_cover_seed42.mp3) · [V3 來源](../outputs/midisag_eval/stage2a/listen/source_V3_soulx_male_example.mp3) · [V3＋C](../outputs/midisag_eval/stage2a/listen/V3_cover_seed42.mp3)

這些檔案模仿真實歌手的聲音，只留在本機，不公開。

## 第二階段 2b（11 月 30 日）：完整副歌，比較三種伴奏

- **素材：**〈約定〉完整的 17 小節副歌（樂譜 78.0–129.0 秒，共 51 秒），降 7 個半音到 A 大調。人工和弦只到 104.2 秒，後半段用 BTC 加上每半小節的低音核對（[chorus_chords.py](chorus_chords.py)）。整段和弦存在 [yueding_chorus_chords.json](yueding_chorus_chords.json)。前半段 BTC 和人工和弦幾乎完全一致；後半段重複前半段的進行，最後四小節改成 A → B7 → E。
- **人聲：**三組共用 V2 的做法，也就是 SoulX-Singer 用周杰倫的提示，照原唱的時間和音高曲線分前後兩段重唱。標註把「不去計較」聽成「不計計較」，重唱前已更正。
- **三組伴奏：**
  - R：原伴奏用 Rubber Band 降調。
  - M：MIDI-SAG，提示用 [a_profile.json](a_profile.json) 的英文描述，和弦用上面的和弦表，在第 27 秒的小節線分兩段接續生成，種子 42、43、44。MIDI-SAG 在程式裡把種子寫死為 42，這裡在呼叫生成時換掉它的亂數產生器；種子 42 的亂數和原版一樣，三個種子的伴奏彼此幾乎不相關（相關係數 −0.04 到 0.03）。
  - S：同一份和弦用 FluidSynth 和 AccoMontage2 附的 General MIDI 音色庫演奏：鋼琴每半小節彈一個和弦，貝斯彈根音，加上基本的鼓。
- **cover：**中間雜訊等級，加上手寫的周杰倫描述和〈擱淺〉參考音訊，每組 2 個種子（[stage2b.json](stage2b.json)，[build_2b.py](build_2b.py)）。

### 結果

| 組 | 唱出的音 | 音高正確 | 歌詞錯誤率 | 和弦（大小三和弦／七和弦） | 編曲和周杰倫的相似度 |
| --- | --- | --- | --- | --- | --- |
| R 來源 | 100% | 88.3% | 1.1% | 88%／83% | 0.908 |
| M 來源（3 個種子） | 100% | 87.2% | 1.1% | 91%／75% | 0.906 |
| S 來源 | 100% | 87.2% | 1.1% | 94%／94% | 0.880 |
| R＋C | 99% | 87.2% | 4.5% | 82%／69% | 0.889 |
| M＋C（3 個種子） | 99% | 87.4% | 4.7% | 90%／63% | 0.895 |
| S＋C | 99% | 88.9% | 5.1% | 91%／64% | 0.868 |

cover 的數字是 2 個 cover 種子的平均，M 再平均 3 個 MIDI-SAG 種子。編曲相似度是 MERT 對周杰倫六首試聽片段的平均，基準如下：他自己的歌彼此是 0.91–0.94（平均 0.925），〈約定〉原曲 0.90，第一階段的女聲 R&B 版 0.885，〈小手拉大手〉0.75。

- **MIDI-SAG 的編曲和原伴奏一樣接近周杰倫，比簡單伴奏接近：**cover 後 M 是 0.891–0.898，R 是 0.889，S 是 0.868。M 和 R 只差 0.006，比 MIDI-SAG 種子之間的差距還小，所以算一樣；兩者都還不到他自己歌曲之間的 0.925。
- **伴奏不影響人聲：**同一個人聲配三種伴奏，cover 後音高正確率都是 87–89%，歌詞錯誤率都是 3–7%。第一階段 MIDI-SAG 版在 noise 0.3–0.4 會掉音高，中間等級就沒有這個問題。
- **MIDI-SAG 大致照和弦，但看種子：**來源的大小三和弦吻合度是 84–96%，種子 44 最差。cover 後三組的七和弦吻合度都降到 53–74%，可能是 cover 簡化了和弦的色彩音。
- **cover 保留各自的編曲：**每版 cover 都最像自己的來源（MERT 0.975–0.984），和第一階段一樣。
- **還要盲聽：**MERT 的差距很小，2a 也看到量測和耳朵有落差，所以 MIDI-SAG 有沒有讓編曲更像周杰倫，要用盲聽確認。

試聽（種子 42）：[R 來源](../outputs/midisag_eval/stage2b/listen/source_R.mp3) · [M42 來源](../outputs/midisag_eval/stage2b/listen/source_M42.mp3) · [S 來源](../outputs/midisag_eval/stage2b/listen/source_S.mp3) · [R＋C](../outputs/midisag_eval/stage2b/listen/R_cover_seed42.mp3) · [M42＋C](../outputs/midisag_eval/stage2b/listen/M42_cover_seed42.mp3) · [M43＋C](../outputs/midisag_eval/stage2b/listen/M43_cover_seed42.mp3) · [M44＋C](../outputs/midisag_eval/stage2b/listen/M44_cover_seed42.mp3) · [S＋C](../outputs/midisag_eval/stage2b/listen/S_cover_seed42.mp3)

### 盲聽

`outputs/midisag_eval/stage2b/blind/` 裡有 A–E 五個片段，分別是 R＋C、三個 M＋C 和 S＋C（cover 種子 42）。順序用固定種子打亂，響度都調到 −18 LUFS（[blind_2b.py](blind_2b.py)）。資料夾裡的 `說明.txt` 請組員專心聽伴奏，因為五個片段的人聲相同。每個人先在 `rating_sheet.csv` 替每個片段評四題 1–5 分：伴奏的編曲像不像周杰倫的抒情 R&B、整體自然度、副歌還認不認得出來、音質。接著在 `pairs_sheet.csv` 做十組二選一，選出伴奏比較像周杰倫的那一個；分析時看 MIDI-SAG 對原伴奏、MIDI-SAG 對簡單伴奏的配對。全部填完前不要打開 `key.json`。這些檔案模仿真實歌手的聲音，只在組內使用，不公開。

### cover 把三種伴奏拉近了

第一次試聽時覺得 A–E 差異不大，但那時注意力都在人聲上，而五版的人聲是同一個。改聽伴奏後，五版其實聽得出不同。量測上，把伴奏分離出來兩兩比較（MERT，cover 種子 42），cover 前三種伴奏明顯不同，cover 後差異縮小 35–60%：

| 比較 | cover 前 | cover 後 |
| --- | --- | --- |
| 原伴奏 vs MIDI-SAG（3 個種子平均） | 0.878 | 0.951 |
| MIDI-SAG vs 簡單伴奏 | 0.798 | 0.868 |
| 原伴奏 vs 簡單伴奏 | 0.798 | 0.877 |
| MIDI-SAG 的種子之間 | 0.946 | 0.964 |

縮最多的是 MIDI-SAG 和原伴奏之間。五個片段確實是五種條件；人聲比伴奏大約 1 dB，cover 前後都一樣，所以不是伴奏被蓋住。在中間雜訊等級，ACE-Step 會把不同的伴奏重新做成比較相近的聲音，但仍聽得出差別。

`outputs/midisag_eval/stage2b/blind_sources/` 是 cover 前的五個來源，一樣打亂順序、調成 −18 LUFS（`blind_2b.py --sources`），可以和 cover 後的那組對照。

### 對 MIDI-SAG 評估的意義（待研究）

流程裡的 cover 是為了讓副歌聽起來像 ACE-Step 生成的聲音，這樣用 repaint 生成的主歌才接得上。但 cover 同時會重新生成伴奏，把 MIDI-SAG 的編曲往共同的聲音拉近。所以 MIDI-SAG 在這個流程裡的效果，取決於它的編曲能撐過 cover 多少。待回答的問題：

- **撐過多少：**cover 後伴奏之間的差異少了 35–60%，但耳朵專心聽伴奏時仍聽得出來。要用盲聽量出 cover 後還剩多少聽得出的差別，以及這些差別是不是讓編曲更像 A。
- **取捨：**cover 讓副歌和生成的主歌一致，卻削弱 MIDI-SAG；不做 cover 能保留 MIDI-SAG 的編曲，但接縫可能變明顯。這要在整首歌裡比較，也就是第三階段。
- **聽的人注意什麼：**同一個人聲放在五版裡，很容易只聽人聲。盲聽要明確請大家聽伴奏。

## 第二階段 2c（11 月 30 日）：照樂譜重唱，換成周杰倫的唱法

V2 用的是周杰倫的聲音，但唱法照的是〈約定〉原唱的音高曲線和節奏，所以聽起來不太像他。這一步改讓 SoulX-Singer 從樂譜唱：節奏照樂譜的 80 BPM，拼音用 pypinyin（「好好地」的「地」改讀 de5），一樣用周杰倫的提示片段（[build_2c.py](build_2c.py)，[stage2c.json](stage2c.json)）。

- **V4：**score 模式，顫音和滑音由 SoulX 自己決定。
- **V5：**先從周杰倫的六首試聽片段量出唱法，再依樂譜畫出音高曲線，讓 SoulX 照著唱（[style_a.py](style_a.py)）。畫曲線的參數經過校正，讓曲線用同一套方法量起來和周杰倫一致：顫音幅度 0.36 半音、4.92 Hz，滑音 35.6 毫秒。
- **V6、V7、V8：**V4 加上「子音提早」，三版的提早量不同，原因和做法見下兩節。V8 是最後採用的規則。

### 卡卡的原因：子音落在拍點上

試聽時 V4 唱法最好，但 V2、V4、V5 三版的節奏都忽快忽慢、聽起來卡卡的。量測的結果（[timing.py](timing.py)）：

- **伴奏沒問題：**三份 MIDI-SAG 伴奏的拍點偏離 80 BPM 的格線都不到 20 毫秒（Beat This!），cover 後也一樣。
- **問題在人聲：**SoulX-Singer 在音符開始時才發子音，所以有子音的字，母音晚了 80–180 毫秒才出來；沒有子音的字則大致準時。母音忽早忽晚，就是「卡卡的」。真人會提早發子音，讓母音落在拍點上。

| 字首（母音比拍點晚多少） | V2 | V4 | V5 |
| --- | --- | --- | --- |
| 擦音、塞擦音（s、sh、x、q、zh…） | 140 毫秒 | 108 毫秒 | 80 毫秒 |
| 送氣塞音（p、t、k） | 180 毫秒 | 150 毫秒 | 55 毫秒 |
| 不送氣塞音（b、d、g） | 100 毫秒 | 100 毫秒 | — |

V6 依 V4 量到的延遲，讓每個字提早開始：擦音、塞擦音提早 110 毫秒，送氣塞音 150，不送氣塞音 100，其他字 30。提早的時間從前一個音的尾巴借，最多借一半，或從樂句前的休止借。不過這張表是用副歌本身量的，b、d、g 開頭的字也提早得太多（換音提早 60–140 毫秒）。

### 提早量的標準：依音長的比例

為了讓提早量換歌也能用，改用〈約定〉的主歌（樂譜 29–78 秒，76 個字）來估，副歌留著驗證（[anticipation.py](anticipation.py)）：

1. 主歌先不提早唱一次，量出每類字首的延遲。
2. 用估出的值再唱一次，依剩下的偏差修正一次。

- **固定毫秒數不能通用（V7）：**用主歌估的固定毫秒數套到副歌，整體早了 31 毫秒。原因是 SoulX 會把子音隨音符拉長：擦音在短音（不到 0.3 秒）只晚約 36 毫秒，長音晚 80–120 毫秒。副歌的短音比主歌多，主歌 35 個擦音只有 2 個是短音，副歌 28 個中有 10 個。
- **改用音長的比例（V8）：**延遲佔音長的比例在主歌和副歌之間對得上，例如擦音是 17.5% 和 18.7%。所以規則改成：每個字提早「自己這個音的長度 × 該類的比例」，最多 0.2 秒。比例存在 [soulx_anticipation.json](soulx_anticipation.json)：

| 字首 | 提早音長的比例 |
| --- | --- |
| 擦音、塞擦音（zh ch sh j q x z c s f h） | 19.2% |
| 送氣塞音（p t k） | 19.2%，主歌只有 3 個字，沿用擦音的比例 |
| 不送氣塞音（b d g） | 19.1% |
| 鼻音、邊音（m n l r） | 11.8% |
| 沒有子音 | 14.2% |

每個字聽起來從哪裡開始，和副歌的拍點相比。有子音而且聲音斷開的字取母音起點，其他字取換音時間，b、d、g 也是依這個規則：

| 副歌 | 平均落點 | 分散程度（10–90%） | 落在拍點 ±50 毫秒內 | 換音偏離超過 60 毫秒 | 音唱到一半斷掉 |
| --- | --- | --- | --- | --- | --- |
| V2（照原唱） | 晚 80 毫秒 | 340 毫秒 | 17% | 21% | 29% |
| V4（不提早） | 晚 59 毫秒 | 241 毫秒 | 33% | 33% | 16% |
| V5（周杰倫參數的曲線） | 早 18 毫秒 | 115 毫秒 | 58% | 0% | 0% |
| V6（固定毫秒，用副歌本身估） | 早 11 毫秒 | 144 毫秒 | 63% | 37% | 11% |
| V7（固定毫秒，用主歌估） | 早 31 毫秒 | 170 毫秒 | 58% | 38% | 17% |
| V8（依音長比例，用主歌估） | 早 4 毫秒 | 178 毫秒 | 56% | 26% | 6% |

V8 沒有用副歌調參數，平均落點卻最準，換音和斷聲也比 V6、V7 少，所以當作標準規則。V6 落在 ±50 毫秒內的比例稍高，是因為它就是用副歌本身估出來的。剩下的分散來自 SoulX 每個字唱法的差異，類別規則修不掉。

主歌裡「念頭」的「頭」，pypinyin 給的是輕聲 tou5，但 SoulX 沒有這個音。所以加了一條通用規則：讀音 SoulX 不認得時，改用這個字其他讀音中第一個 SoulX 認得的。

### 聽到卡的字：原唱其實會搶拍

V8 的乾人聲試聽時，「我約定」「自己」「很快要」「透明」「傻傻愛你」仍然搶拍、拖拍、一頓一頓。逐字比對後發現兩件事：

- **原唱會搶拍：**原唱整體比樂譜早 39 毫秒（中位數），0.75 秒以上的長音更早，達 90 毫秒；45% 的字比樂譜早 50 毫秒以上。樂譜把這些搶拍記在拍點上，SoulX 照樂譜唱，熟悉這首歌的人就會覺得晚。被點名的字偏離樂譜 62 毫秒，其他字 50 毫秒。
- **比例規則讓沒有子音的長音提早太多：**例如「要」提早了 94 毫秒，結果早到 137 毫秒。

所以再做兩版（[build_2c.py](build_2c.py)）：

- **V8b：**照樂譜。擦音、塞擦音、送氣與不送氣塞音照比例提早；m、n、l、r 和沒有子音的字固定提早 30 毫秒。
- **V9：**提早規則同 V8b，但每個字的時間照原唱。音高仍照樂譜，同一個字裡幾個音的長短比例也照樂譜。

| | 拍點依據 | 平均落點 | 分散程度（10–90%） | 落在 ±50 毫秒內 | 前後字的跳動 | 各類字首 |
| --- | --- | --- | --- | --- | --- | --- |
| V8 | 樂譜 | 早 4 毫秒 | 178 毫秒 | 56% | 66 毫秒 | m n l r 早 55，沒有子音的早 23 |
| V8b | 樂譜 | 晚 9 毫秒 | 164 毫秒 | 58% | 56 毫秒 | 都在 ±30 毫秒內 |
| V9 | 原唱 | 晚 16 毫秒 | 144 毫秒 | 58% | 64 毫秒 | 沒有子音的晚 45 |

試聽乾人聲：[V8](../outputs/midisag_eval/stage2c/listen/V8_dry_vocal.mp3) · [V8b](../outputs/midisag_eval/stage2c/listen/V8b_dry_vocal.mp3) · [V9](../outputs/midisag_eval/stage2c/listen/V9_dry_vocal.mp3)

加入這兩版後，設定檔把混音總音量固定在 −1.77 dB（`master_gain_db`），之後再加版本，也不會改動已經做過 cover 的來源檔。

### 逐字校正（V8c）

V8b 試聽大致不錯，但「往事不」和「不讓對方」仍然忽快忽慢。逐字看，問題出在同一類字的表現不一致：SoulX 對 b、d、g 開頭的字，有時停一下聲帶，有時直接連過去，所以「不」早了 155 毫秒，「許」卻晚了 117 毫秒。類別規則只能把平均拉回拍點，修不了個別的字。

所以改成自動的逐字回饋（[refine_timing.py](refine_timing.py)）：唱一次，量出每個字的落點，每個字的提早量加上 0.8 倍的偏差，再唱一次。每輪最多改 100 毫秒，提早量限制在 −60 到 200 毫秒之間。從 V8b 開始跑三輪：

| | 落點分散程度 | 落在 ±50 毫秒內 | 前後字的跳動 |
| --- | --- | --- | --- |
| V8b | 163 毫秒 | 58% | 56 毫秒 |
| 第 1 輪 | 95 毫秒 | 78% | 41 毫秒 |
| 第 2 輪 | 93 毫秒 | 82% | 40 毫秒 |
| 第 3 輪 | 86 毫秒 | 78% | 39 毫秒 |

採用落在 ±50 毫秒內最多的第 2 輪，稱為 V8c。

- **修好的：**「往事不許提」從 0／+55／−155／+117／+55 毫秒變成 −31／+35／−5／−2／−5。
- **沒收斂的：**「不讓對方擔心」的「不、對、擔」在各輪之間忽早忽晚。SoulX 對這幾個字是在兩種唱法之間跳，校正無法完全收斂；第 2 輪分別是 +35／−49／−55 毫秒。

試聽：[V8c 乾人聲](../outputs/midisag_eval/stage2c/listen/V8c_dry_vocal.mp3) · [V8c cover 後](../outputs/midisag_eval/stage2c/listen/V8c_cover_seed42.mp3)

### 唱法和結果

量到的唱法（長音的顫音，以及相鄰兩音之間從 20% 滑到 80% 的時間）：

| | 顫音速度 | 顫音幅度 | 滑音時間 |
| --- | --- | --- | --- |
| 周杰倫（6 首，72 個長音、134 個滑音） | 4.9 Hz | 25 cents | 40 毫秒 |
| 〈約定〉原唱 | 6.5 Hz | 25 cents | 27 毫秒 |
| V2，cover 前 → 後 | 6.3 → 5.7–5.9 Hz | 27 → 24 cents | 30 → 29–34 毫秒 |
| V4，cover 前 → 後 | 5.5 → 4.4–5.0 Hz | 37 → 21–28 cents | 37 → 34–35 毫秒 |
| V5，cover 前 → 後 | 4.8 → 5.0 Hz | 23 → 22–23 cents | 43 → 36–38 毫秒 |
| V6，cover 前 → 後 | 4.8 → 4.5–4.9 Hz | 27 → 22–25 cents | 35 → 32–39 毫秒 |

各版都放在 2b 的 MIDI-SAG 伴奏（種子 43）上做 cover，結果是 2 個種子的平均。加入 V6 後，共用的混音總音量變成 −1.77 dB，所以全部重新做了 cover，表中是最後一次的數字。同樣的來源和種子重做 cover，歌詞錯誤率會差 1–2 個百分點，例如 V2 從 6.2% 變成 4.5%：

| | 音高照樂譜 | 歌詞錯誤率 | 聲音像周杰倫（WavLM） |
| --- | --- | --- | --- |
| V2 | 87% | 4.5% | 0.959 |
| V4 | 85% | 6.8% | 0.974 |
| V5 | 98% | 11.4% | 0.974 |
| V6 | 98% | 6.2% | 0.972 |
| V7 | 95% | 6.2% | 0.968 |
| V8 | 97% | 4.5% | 0.975 |

- **V6、V8 保留了 V4 的唱法，而且更接近周杰倫：**換音時間修正後，SoulX 自己產生的顫音也從 37 cents、5.5 Hz 變成 27 cents、4.8 Hz（V6）。音高照樂譜的比例從 85% 升到 97–98%，原本是換音太晚，讓音的中段唱錯。
- **V5 的歌詞最含糊：**例如「要喊停」被辨識成「要安靜」，「傻傻愛你」少了「愛」。
- **V2 一直保留原唱較快的顫音和較短的滑音。**

試聽：乾人聲 [V2](../outputs/midisag_eval/stage2c/listen/V2_dry_vocal.mp3) · [V4](../outputs/midisag_eval/stage2c/listen/V4_dry_vocal.mp3) · [V5](../outputs/midisag_eval/stage2c/listen/V5_dry_vocal.mp3) · [V6](../outputs/midisag_eval/stage2c/listen/V6_dry_vocal.mp3) · [V7](../outputs/midisag_eval/stage2c/listen/V7_dry_vocal.mp3) · [V8](../outputs/midisag_eval/stage2c/listen/V8_dry_vocal.mp3)；cover 後（種子 42） [V2](../outputs/midisag_eval/stage2c/listen/V2_cover_seed42.mp3) · [V4](../outputs/midisag_eval/stage2c/listen/V4_cover_seed42.mp3) · [V5](../outputs/midisag_eval/stage2c/listen/V5_cover_seed42.mp3) · [V6](../outputs/midisag_eval/stage2c/listen/V6_cover_seed42.mp3) · [V7](../outputs/midisag_eval/stage2c/listen/V7_cover_seed42.mp3) · [V8](../outputs/midisag_eval/stage2c/listen/V8_cover_seed42.mp3)

### 換成歌聲轉換（SoulX-Singer-SVC）

V2–V8c 都是 SoulX-Singer 重新合成，子音的時間由模型自己排，所以會卡。歌聲轉換改用〈約定〉原唱真人唱的那一遍（`third_party/yueding/source_vocal.wav` 的 48.46–99.46 秒），保留她的節奏、子音和換氣，只換音色（[build_svc.py](build_svc.py)、[stage2c_svc.json](stage2c_svc.json)）。模型是 SoulX-Singer-SVC（Soul-AILab，Apache-2.0，2026-03-16 釋出），聲音提示和 V8b 相同。

- **S1：**原唱的音高曲線降 7 個半音，中位數 B3，和周杰倫相同。
- **S2：**S1 的 22 個長音上，顫音換成周杰倫的（原唱約 6.5 Hz，周杰倫 4.9 Hz、峰值 0.36 個半音），其他音高轉折照原唱。

三版配同一個 MIDI-SAG 伴奏和總增益（V8b 的混音和 2c 逐位元相同），cover 2 個種子：

| 版本 | 音高正確（來源 → cover） | 歌詞錯誤率（來源 → cover） | 和周杰倫的聲音相似度（來源 → cover） |
| --- | --- | --- | --- |
| V8b | 96.8% → 97.9–98.9% | 2.3% → 3.4–4.5% | 0.977 → 0.970–0.971 |
| S1 | 89.4% → 85.1–88.3% | 6.8% → 2.3–4.5% | 0.974 → 0.948–0.955 |
| S2 | 89.4% → 87.2% | 5.7% → 2.3–3.4% | 0.972 → 0.943–0.957 |

- **節奏：**S1 和原唱錄音在 [timing.py](timing.py) 的每一項幾乎相同（落點中位數都是 80 ms，相鄰字的跳動 83 和 81 ms），SVC 完整保留了她的節奏。但 timing.py 是為 SoulX 的合成設計的：真人的氣音和滑音讓 30% 的長音中間有斷點，基準挪動幾十毫秒結果就大幅改變，所以這些數字不能拿來比較真人和合成的節奏，要用聽的。
- **音高：**S1、S2 唱的是原唱實際唱的音，和樂譜有約 10% 不同（照她的音高曲線合成的 V2 也是 85%）。
- **歌詞：**來源比 V8b 含糊一點，cover 後差不多。
- **像不像周杰倫：**來源差不多；cover 後 SVC 的兩版低 0.015–0.03，WavLM 對男聲之間的分辨力有限，要用聽的判斷。

#### 改掉原唱的推拉（R50、R100、RJ）

聽起來 SVC 比較好，但句子往前衝、往後拖的推拉仍是原唱的。這幾版在轉換前先移動她的字（[build_svc.py](build_svc.py) 的 `warp`）：

- **推拉怎麼算：**每個字她開始唱的時間（她的標註；V2 照標註合成的音高和她的錄音在每一段都對齊在 0 ms）減去樂譜的時間，取這個字和同一句前後各兩個字的中位數，再減去整段副歌的中位數。她整體比樂譜早 39 ms，推拉的 10–90% 範圍是 −66 到 +34 ms，最大 106 ms。
- **R50、R100：**拿掉一半或全部的推拉。每個字子音提早的時間和她整體的提早都保留。Rubber Band（pedalboard）在字和字之間用逐段變化的速度一次伸縮（0.78–1.22 倍）；用 DTW 對兩份錄音檢查，字落下的位置和目標的差距中位數在 6 ms 以內，90% 在 17 ms 以內。
- **RJ：**周杰倫其實不拖拍。用同一個方法量母音起音相對 16 分音符格線的位置：他六首共 123 個起音，平均 −1.8 ms；原唱 52 個，+22.3 ms（`lag` 步驟，拍點用 Beat This!）。所以 RJ 是 R100 整體提早 24 ms。
- **v：**同 S2，長音換成周杰倫的顫音。

| 版本 | 音高轉換點對樂譜：中位數、10–90% | 50 ms 內 | 相鄰轉換的跳動 | 音高正確（來源） | 歌詞錯誤率（cover） |
| --- | --- | --- | --- | --- | --- |
| S1 | +29 ms，−46 到 +119 | 59% | 80 ms | 89.4% | 2.3–4.5% |
| R50 | +14 ms，−48 到 +127 | 56% | 81 ms | 86.2% | 3.4% |
| R100 | +20 ms，−38 到 +92 | 66% | 67 ms | 81.9% | 2.3–4.5% |
| RJ | +1 ms，−61 到 +144 | 63% | 83 ms | 86.2% | 3.4–5.7% |

- **效果不大：**移的是標註裡字的起點，也就是子音開始的時間；耳朵聽到的節奏是母音和音高轉換的時間，兩者不完全一致。R100 稍微穩一點（範圍窄 35 ms，跳動少 13 ms），R50 量不出差別。RJ 和 R100 只差一個固定位移，量出的範圍卻差很多，表示這個量法在約 40 個轉換點上誤差也不小。
- **音高正確率下降：**移動後，有幾個 0.19–0.38 秒的短音中段量到前後音的滑音。輸入的音高曲線就已經下降（90.4% → 84.0%），不是 SVC 唱錯。
- **其他：**和周杰倫的聲音相似度、cover 後的歌詞錯誤率，各版都差不多。

試聽：`outputs/midisag_eval/stage2c_svc/listen/`，乾人聲（`*_dry_vocal.mp3`，都調到 −18 LUFS）和 cover（`*_seed42.mp3`、`*_seed43.mp3`）。這些檔案模仿真實歌手的聲音，只留在本機，不公開。

## 第三階段的準備：主歌歌詞

主歌歌詞由 SongComposer 續寫〈約定〉的副歌（[verse_lyrics.py](verse_lyrics.py)）。給完整 8 句副歌時，它幾乎都在照抄副歌，沒有一組能用。只給前 4 句才寫出新句子，但有贅字、重複的句子，還有切在詞中間的句子（例如「再見面不是朋」），規則排出的第一名正好就是這種。所以改從候選中挑完整的句子（[stage3_verse.json](stage3_verse.json)）：

> 我知道我们都是不同路人 / 那时的你和我有没有变 / 这句话藏在我心底好久了 / 如果那天你说留在这里别走开
>
> 尾奏：我一直在等你

之後改用本地的 Qwen3-8B（`Qwen/Qwen3-8B`，Apache-2.0）寫詞（[verse_lyrics_llm.py](verse_lyrics_llm.py)）。模型以 4-bit 載入，約佔 6 GB 顯存，關閉思考模式，每個種子生成一組，再用程式檢查：4 句、每句 9–12 字、不能是副歌的句子、第 2 和第 4 句押 i／in／ing 韻、尾奏 6–8 字。

- **第一輪（8 組）：**每一組都把第 4 句寫成「你我约定」，因為提示說「最後一句要接到『你我约定』」；多數漏掉尾奏，字數也常不合。
- **第二輪（12 組）：**提示明講主歌裡不要出現「你我约定」，並示範輸出格式、請它每句標字數。它把格式範例的「主歌第一句」也照抄成一行，檢查程式改成略過這種行。1 組完全通過，3 組只差尾奏或一句的字數：

| 組 | 主歌 | 尾奏 | 檢查 |
| --- | --- | --- | --- |
| 4 | 路灯下你我牵手走过四季 / 承诺像星星挂在夜空里 / 风吹不散那句没说出口 / 别让泪水模糊了眼睛 | 别让承诺随风飘零 | 通過 |
| 9 | 路灯下你我牵手走过四季 / 你说要替我擦去所有泪滴 / 沉默里藏着未说的依稀 / 此刻誓言在风里清晰 | 风里清晰 | 尾奏 4 字 |
| 10 | 路灯下你我牵手走过四季 / 承诺要彼此温暖不离弃 / 风吹过也记得你呼吸 / 别怕黑夜漫长无期 | 等天亮再继续 | 第 4 句 8 字 |
| 11 | 路灯下你说要陪我走完这一程 / 手心的温度比夜还清醒 / 风吹过街角的落叶像信 / 转身时你眼中有星 | 别让承诺随风冷 | 第 1 句 13 字，第 4 句 8 字 |

全部候選在 `outputs/midisag_eval/stage3/verse_lyrics/qwen3/round2/candidates.json`。

## 第三階段（11 月 30 日）：整首歌

在 V8b 唱的副歌前後補上新的主歌和尾奏，看四種副歌放進整首歌的效果（[stage3.py](stage3.py)、[stage3.json](stage3.json)）。整首 87 秒，80 BPM，A 大調：8 小節主歌（0–24 秒）、17 小節副歌（24–75 秒）、4 小節尾奏（75–87 秒）。

| 組 | 副歌 | 做法 |
| --- | --- | --- |
| R+C | V8b + 移調的原伴奏 | 先 cover 副歌（2c 的設定：strength 1.0、noise 0.45、shift 2），再補主歌、尾奏 |
| M+C | V8b + MIDI-SAG（種子 43，以 V8b 為條件） | 同上 |
| M | 同上 | 副歌不 cover，直接補主歌、尾奏 |
| M_songC | 同上 | 補完後整首再 cover 一次 |

主歌、尾奏用 ACE-Step repaint 依序補上（turbo 8 步、shift 3、balanced 模式、不正規化、整首的歌詞、A 的描述和參考音檔），每組 2 個種子（42、43）。balanced 模式會把補寫範圍以外的音訊換回原本的。最後的版本補寫 0–26.07 秒和 73.52–87 秒（見下面的「接縫」），副歌從人聲進來到唱完（26.12–73.47 秒）都和送進去的完全一樣（差異只剩浮點誤差，約 −248 dB），只有 M_songC 最後的 cover 會重畫整首。

各次的成品都留著（`outputs/midisag_eval/stage3/` 下）：`run1/` 只用音量挑候選；`run2/` 用歌詞挑候選，補寫範圍剛好是主歌和尾奏的小節；`run3/` 把接縫移到人聲空檔；最後的版本在 `stage3/` 本身。

### 歌詞：用辨識結果挑候選

第一次（`run1/`）只用音量挑候選。尾奏大多重唱副歌最後一句（例如「计较功比不公平」），主歌大多漏掉第一句。repaint 的歌詞是整首一起給的，哪一句唱在哪裡由模型自己決定。所以改成：

- 每段生成 6 個候選，用 Paraformer 辨識（每 12 秒一段，[score_lyrics.py](score_lyrics.py)），選錯字率最低的；同分時選音量最接近副歌的。
- 最好的候選錯字率仍高於 40% 時，換種子再生成 6 個，最多 3 批。

`run2/` 成品的人聲軌重新辨識的結果（[stage3_check.py](stage3_check.py)）：

| 歌 | 主歌錯字率 | 尾奏聽到的字（應為「别让承诺随风飘零」） | 尾奏錯字率 | 尾奏的批數 |
| --- | --- | --- | --- | --- |
| R+C 42 | 35% | 别让承诺随风飘零 | 0% | 1 |
| R+C 43 | 10% | 别让心动随风飘零 | 25% | 1 |
| M+C 42 | 17.5% | 别让承诺忘不掉 | 50% | 3 |
| M+C 43 | 20% | 别让前路随风飘零 | 25% | 1 |
| M 42 | 27.5% | 别让什么我 | 75% | 3 |
| M 43 | 20% | 我遇见一盏空空的飘零 | 100% | 3 |
| M_songC 42 | 17.5% | 随风飘零 | 50% | 3 |
| M_songC 43 | 17.5% | 嗡嗡投屏 | 100% | 3 |

- **主歌：**四句都唱到了。錯的多是個別的字，例如「你我」唱成「的」，或漏掉「承诺像」。
- **尾奏：**副歌有 cover 的兩組唱得出來。副歌沒 cover 的 M 和 M_songC，18 個候選裡約一半在尾奏不出聲，其餘大多混進副歌最後一句的字（「傻傻爱你不去计较公平不公平」）。

接縫移到人聲空檔後（下一節），8 首的尾奏都唱出「别让承诺随风飘零」（偶爾錯一個字，或在後面多幾聲即興），每段都在第一批候選就找到。尾奏從副歌最後一個字唱完就開始補，ACE 不再接在「歌曲已經結束」的地方。主歌錯字率 15–37.5%：「眼睛」之後，ACE 會在副歌第一拍多唱一個約 1 秒的長音（24.05–25.1 秒），Paraformer 每首聽成不同的字（「记忆」「爱情」「心」），應該是即興的拖音，不是歌詞。

### MIDI-SAG 的伴奏在副歌結尾自己收掉

MIDI-SAG 的伴奏（`backing_M43`）最後 2 秒從約 −24 dB 掉到 −30 dB，原伴奏則維持在 −22 到 −24 dB。混音只有 95 ms 的淡出，所以這個衰減是 MIDI-SAG 生成時在視窗結尾收尾造成的：每個視窗固定 47.55 秒，副歌最後一段剛好切在視窗結尾，模型把那裡當成一首歌的結束。人聲在副歌結束前約 1.5 秒唱完，所以最後一個字就唱在正在淡出的伴奏上。cover 把它當成歌曲的結尾，衰減更深（M+C 最後一秒 −36 到 −40 dB）。

- **尾奏不唱：**`run2/` 的 M 組尾奏常常不出聲，因為前面的音樂聽起來已經結束了。尾奏改成從最後一個字之後開始補，就都唱出來了。
- **對 MIDI-SAG 評估的意義：**把 MIDI-SAG 的輸出放進整首歌時，要讓它生成超過段落結尾的部分再切，不然每個生成視窗都會像一首歌的結尾。這需要重新生成副歌後半的 MIDI-SAG 伴奏，還沒做。

### 接縫

`run2/` 聽起來主歌接副歌、副歌接尾奏都不順。量到的原因：

- **主歌接副歌：**副歌人聲在副歌開始 2.12 秒後才進來，前面是原曲本來就很小聲的前導（原伴奏 −28 到 −31 dB，cover 後 −35 到 −41 dB）。補寫範圍剛好到 24 秒，ACE 的主歌唱到 24.0 秒，最後一個字被切斷，接著音量掉 18–21 dB（R+C），2 秒後副歌才進來。
- **副歌接尾奏：**MIDI-SAG 的組，副歌最後 2 秒已經淡出，尾奏在 75 秒一開始就是重拍，從 −30 到 −40 dB 跳到 −8 到 −11 dB。
- **ACE 的接縫：**balanced 模式（strength 0.5）把原音貼回去時，只有 25 ms 的線性交叉淡化。

修法（[stage3.json](stage3.json) 的 `seam`）：

1. **補寫範圍移到副歌人聲的空檔**（`run3/`）：主歌補到人聲第一個聲音前 0.05 秒（26.07 秒），尾奏從最後一個聲音後 0.05 秒開始（73.52 秒）。副歌開頭的前導和結尾的尾巴改由 ACE 生成，人聲完全不動。
2. **換掉 ACE 的接縫**（`run3/`）：補寫範圍外完全是原音；交叉淡化改成在範圍內 0.25 秒、等功率。
3. **淡出的副歌接慢慢淡入的尾奏**（最後的版本，只重跑 MIDI-SAG 的 6 首）：副歌在尾奏前 0.5 秒比整段中位數低 4.5 dB 以上時，尾奏改成從 73.52 秒慢慢淡入（sin²），到 75 秒的第一拍才是原音量。各組的數值：R+C +1.9、+3.5 dB；M、M_songC −6.1 dB；M+C −13.5、−16.8 dB。

| 歌 | 副歌前導最小聲的 0.2 秒比主歌低多少：`run2/` → 最後 | 副歌接尾奏最大的 0.2 秒跳動：`run3/` → 最後 |
| --- | --- | --- |
| R+C 42 | 21.3 → 10.6 dB | 4.3 → 4.3 dB |
| R+C 43 | 18.1 → 5.5 dB | 2.0 → 2.0 dB |
| M+C 42 | 10.0 → 8.2 dB | 22.5 → 12.6 dB |
| M+C 43 | 10.0 → 15.3 dB | 5.8 → 7.0 dB |
| M 42 | 8.1 → 6.5 dB | 10.1 → 4.8 dB |
| M 43 | 8.8 → 7.5 dB | 9.1 → 4.4 dB |
| M_songC 42 | 10.1 → 7.6 dB | 12.6 → 12.8 dB |
| M_songC 43 | 10.0 → 8.5 dB | 9.4 → 16.2 dB |

- **主歌接副歌：**接縫處的頻譜變化，從大於副歌內 69–100% 的小節線降到 0–50%，和副歌裡一般的小節線差不多。主歌的最後一個字不再被切掉，會唱到 25.1–25.6 秒才收尾。M+C 43 的前導反而更小聲，可能是 ACE 在副歌前停了一下，要用聽的判斷。
- **副歌接尾奏：**R+C 一直都平順。M 的跳動減半。M+C 42 從 22.5 降到 12.6 dB，43 不變。M_songC 最後整首 cover 一次，會把接縫重畫，所以沒有改善。MIDI-SAG 的組，副歌最後一個字仍唱在淡出的伴奏上，要根治得重新生成伴奏（上一節）。

`stage3.py` 會把每段生成時接縫前的原始音訊存成 `steps/<歌>/pass1_raw.wav`、`pass2_raw.wav`，之後要調交叉淡化可以直接重接，不必重新生成。

### 其他量測（最後的版本）

- **速度和調：**主歌、尾奏和副歌的拍點相位差：MIDI-SAG 的組在 10 ms 以內，R+C 在 30 ms 以內（原伴奏本身比 80 BPM 的格線早約 50 ms）。調性都在 A 大調一族（A 大調、升 f 小調、E 大調）。
- **同一個歌手（WavLM）：**主歌對副歌 0.95–0.99；主歌對周杰倫 0.93–0.97，副歌對周杰倫 0.96–0.98。
- **伴奏風格一致（MERT，主歌對副歌的伴奏）：**R+C 0.95、M+C 0.94–0.96、M_songC 0.93–0.96、M 0.92。副歌不 cover 時，MIDI-SAG 的編曲和 ACE 補的主歌差最多。
- **MIDI-SAG 還剩多少（MERT，副歌的伴奏對兩種原始伴奏）：**

| 組 | 對 MIDI-SAG 伴奏 | 對原伴奏 |
| --- | --- | --- |
| M | 0.996–0.997 | 0.874 |
| M+C | 0.960–0.961 | 0.887–0.888 |
| M_songC | 0.955–0.962 | 0.884–0.894 |
| R+C（對照） | 0.894–0.895 | 0.925 |

cover 之後，MIDI-SAG 的副歌仍然明顯比較像 MIDI-SAG（0.96 對 0.89）。和 2b 的結論一樣：cover 把兩種伴奏拉近，但沒有抹掉 MIDI-SAG 的編曲。

試聽：`outputs/midisag_eval/stage3/listen/` 裡的 8 首 MP3（最後的版本），對照用的在 `run2/listen/`、`run3/listen/`。

### 換成 SVC 人聲（R100、RJv）

聽過 2c 的歌聲轉換後，副歌人聲改用 R100 和 RJv（[stage3_svc.py](stage3_svc.py) 產生 `stage3_R100.json`、`stage3_RJv.json`，輸出在 `outputs/midisag_eval/stage3_R100/`、`stage3_RJv/`）。MIDI-SAG（種子 43）以各自的人聲重新生成，原伴奏、四種副歌、種子、接縫和挑歌詞的規則都和上面相同。

第一次（各自的 `run1/`）聽起來副歌的音質明顯比主歌和尾奏差。量到的原因：

- **頻寬：**SoulX-Singer 和 SoulX-Singer-SVC 的聲碼器是 24 kHz，人聲 12 kHz 以上幾乎是空的；原伴奏降 7 個半音後，上限只剩約 10.7 kHz。ACE 生成的主歌和尾奏是 48 kHz。副歌的人聲軌在 12 kHz 以上比前後少 16–18 dB（中位數），R+C 的整個混音少 15–18 dB。V8b 那輪也一樣（M 的人聲軌少 27 dB）。
- **動態被壓平：**和原唱錄音比（各以自己最大的音量為準），轉換後唱歌的部分大 4.7 dB，吸氣和子音大 8–9 dB，副歌第一個字前的吸氣大 11 dB。
- **接縫被吸氣帶偏：**`stage3.py` 把這口吸氣當成人聲的開始，主歌在副歌開始後 1.0–1.4 秒就結束，放大的吸氣留在接縫後面。
- **乾的單聲道人聲：**ACE 的主歌人聲有混音和空間感。

處理（`stage3_svc.py`，依序）：

1. **還原她的音量起伏：**每 10 ms 一格，比較她的錄音和轉換結果各自相對「唱歌時中位數」的音量，平滑 30 ms 後，限制在 −20 到 +3 dB 之間補回去。吸氣和子音回到和唱歌一致的比例（+8.4 → +3.1 dB，唱歌是 +2.9 dB）。
2. **補高頻：**AudioSR（[bwe.py](bwe.py)）補人聲 11.5 kHz 以上、原伴奏 10 kHz 以上，以下保留原本的聲音。AudioSR 補得太亮（原伴奏 12–16 kHz 比 8–10 kHz 還高 9 dB），所以把補上的部分調到 12 kHz 以上佔全部能量的 −32 dB（人聲）和 −31 dB（伴奏），和 ACE 主歌相同。補上的高頻和原本 6–11 kHz 的起伏對齊在 3 ms 內。
3. **接縫依「開始唱」的時間：**用有音高的段落決定副歌人聲的範圍（2.06–49.74 秒），吸氣交給 ACE 重新生成。
4. **人聲加殘響：**混音時加一點立體殘響（pedalboard Reverb，room 0.5、wet 0.15），R 和 M 兩種伴奏相同。

副歌減去主歌和尾奏的平均（每種副歌 2 個種子，取中位數）：

| | R100 第一次 → 處理後 | RJv 第一次 → 處理後 |
| --- | --- | --- |
| 人聲軌 12 kHz 以上 | −18.4 → −4.5 dB | −16.5 → −3.3 dB |
| 混音 12 kHz 以上（R+C） | −18 → −3 到 −4 dB | −15 到 −17 → −3 dB |
| 立體聲寬度 | −3.8 → −3.5 dB | −3.8 → −3.1 dB |
| 主歌接副歌（大於小節線的比例） | 中位數約 78% → 47% | 中位數約 69% → 34% |

- **高頻的落差大致補平了，主歌接副歌也順了很多。**
- **還沒解決：**MIDI-SAG 的組副歌仍比前後窄 3–5 dB，因為 MIDI-SAG 的伴奏本身比較窄（R+C 沒有這個落差）；副歌接尾奏仍有 MIDI-SAG 結尾淡出的落差。
- **歌詞：**主歌錯字率 10–40%，尾奏每首都唱出「别让承诺随风飘零」（偶爾錯一兩個字，或多唱一次、加幾聲即興）。

試聽：`outputs/midisag_eval/stage3_R100/listen/`、`stage3_RJv/listen/`，第一次的在各自的 `run1/listen/`。這些檔案模仿真實歌手的聲音，只留在本機，不公開。

## 英文 B 的候選（11 月 30 日）

找有名、但不是 R&B 的英文歌，取副歌改編成 R&B（[fetch_b_candidates.py](fetch_b_candidates.py)、[check_b_candidates.py](check_b_candidates.py)）。音訊是 iTunes 官方的 30 秒試聽片段，只在本機分析，不分享。17 首裡 Green Day 找不到原版，其餘 16 首的試聽片段不一定剛好是副歌：

- 只找副歌關鍵字，會漏掉 Whisper 聽錯的歌（例如把 titanium 聽成 "tight and I'll hang on"），也會把主歌裡同樣的字當成副歌（Let It Be）。所以副歌的位置是依 Whisper 每個字的時間，對照歌曲結構手動標的（`CHORUS`）。
- 音域取副歌內唱出的音（5%／50%／95%），移調量讓副歌音域的中心對齊周杰倫（F3–F4 的中間）。
- 速度是 Beat This! 量的，有些是兩倍速。調是 30 秒片段估的，可能差一個五度。

| 歌（年份） | 曲風 | 主唱 | 片段裡的副歌 | 速度 | 調 | 副歌音域 → 移調後 |
| --- | --- | --- | --- | --- | --- | --- |
| Linkin Park – Numb（2003） | nu metal | 男 | 完整，18.5 秒 | 111 | 升 f 小調 | E4–G#4 → −7 → A3–C#4 |
| Paramore – The Only Exception（2009） | 另類搖滾 | 女 | 完整，21 秒 | 136 | B 大調 | F#3–D#4 → 0 |
| David Guetta ft. Sia – Titanium（2011） | EDM | 女 | 少最後一句，26.7 秒 | 125 | 降 B 大調 | A#3–D5 → −7 → D#3–G4 |
| John Denver – Take Me Home, Country Roads（1971） | 民謠鄉村 | 男 | 少開頭兩個字，21.3 秒 | 167 | A 大調 | G#3–F#4 → −2 → F#3–E4 |
| Avril Lavigne – Complicated（2002） | 流行搖滾 | 女 | 前 2/3，16.7 秒 | 79 | F 大調 | D#4–C5 → −9 → F#3–D#4 |
| ABBA – Dancing Queen（1976） | 歐洲流行（帶 disco） | 女 | 後半，17.5 秒 | 100 | A 大調 | F#4–C5 → −10 → G#3–D4 |
| Taylor Swift – Love Story（2008） | 鄉村流行 | 女 | 前 3 句，11.7 秒 | 120 | A 大調 | C4–F#4 → −4 → G#3–D4 |
| Coldplay – Viva la Vida（2008） | 另類搖滾 | 男 | 只有第一句，4.5 秒 | 136 | 降 A 大調 | — |
| The Beatles – Let It Be（1970） | 經典搖滾 | 男 | 只有最後一句，4 秒 | 73 | C 大調 | — |

沒有副歌的：Journey、Bon Jovi、Oasis、The Lumineers（主歌）、The Killers、Shania Twain（副歌前的段落）、Avicii（純音樂段落）。

周杰倫的音域是 F3–F4。Titanium 的副歌寬 16 個半音，移調後仍超出上下限；其餘完整或接近完整的副歌都放得進去。Dancing Queen 帶 disco，和 R&B 比較接近。

## 重做

在 `final` 下執行：

```powershell
C:\Users\alexs\ACE-Step-1.5\.venv\Scripts\python.exe .\midisag_eval\cover.py .\midisag_eval\stage1.json
.\.venv-prep\Scripts\python.exe .\midisag_eval\measure.py .\midisag_eval\stage1.json
.\.venv\Scripts\python.exe .\midisag_eval\embed.py .\midisag_eval\stage1.json
# 診斷：每次改一項設定
C:\Users\alexs\ACE-Step-1.5\.venv\Scripts\python.exe .\midisag_eval\diagnose_cover.py .\midisag_eval\stage1.json R
```

中間等級把三行的 `stage1.json` 換成 `stage1_mid.json`。

2a 先準備 A 的資料和四種來源，再跑同樣三支程式：

```powershell
.\.venv\Scripts\python.exe .\midisag_eval\fetch_singer_a.py           # 試聽片段
.\.venv-prep\Scripts\python.exe .\midisag_eval\profile_a.py           # 分離人聲、音域、速度、逐句辨識
.\.venv-prep\Scripts\python.exe .\midisag_eval\pick_prompt_a.py       # SoulX 的聲音提示
C:\Users\alexs\ACE-Step-1.5\.venv\Scripts\python.exe .\midisag_eval\caption_a.py   # 語言模型的描述（只作紀錄）
.\.venv\Scripts\python.exe .\midisag_eval\build_2a.py .\midisag_eval\stage2a.json
C:\Users\alexs\ACE-Step-1.5\.venv\Scripts\python.exe .\midisag_eval\cover.py .\midisag_eval\stage2a.json
.\.venv-prep\Scripts\python.exe .\midisag_eval\measure.py .\midisag_eval\stage2a.json
.\.venv\Scripts\python.exe .\midisag_eval\embed.py .\midisag_eval\stage2a.json
```

`build_2a.py` 的 Rubber Band 來自 `.venv` 裡的 pedalboard（安裝指令見 [analysis/README.md](../analysis/README.md)）。

2b：

```powershell
.\.venv-prep\Scripts\python.exe .\midisag_eval\chorus_chords.py                       # 後半段和弦的依據
.\.venv\Scripts\python.exe .\midisag_eval\build_2b.py .\midisag_eval\stage2b.json      # 人聲、三組伴奏、混音
C:\Users\alexs\ACE-Step-1.5\.venv\Scripts\python.exe .\midisag_eval\cover.py .\midisag_eval\stage2b.json
.\.venv-prep\Scripts\python.exe .\midisag_eval\measure.py .\midisag_eval\stage2b.json
.\.venv\Scripts\python.exe .\midisag_eval\embed.py .\midisag_eval\stage2b.json
.\.venv\Scripts\python.exe .\midisag_eval\blind_2b.py .\midisag_eval\stage2b.json      # 盲聽素材
```

2c 和主歌歌詞：

```powershell
.\.venv-prep\Scripts\python.exe .\midisag_eval\style_a.py                              # 周杰倫和原唱的唱法，校正 V5 的參數
.\.venv\Scripts\python.exe .\midisag_eval\build_2c.py .\midisag_eval\stage2c.json      # V4、V5、V6 重唱並混音（--only V6 只重唱 V6）
# 之後同樣跑 cover.py、measure.py、embed.py（設定檔換成 stage2c.json）
.\.venv\Scripts\python.exe .\midisag_eval\verse_lyrics.py .\midisag_eval\stage2b.json --lines 4   # SongComposer 寫主歌
C:\Users\alexs\ACE-Step-1.5\.venv\Scripts\python.exe .\midisag_eval\verse_lyrics_llm.py .\midisag_eval\stage2c.json --round 2   # Qwen3-8B 寫主歌
```

提早量的比例（主歌估，副歌驗證）：

```powershell
$a = ".\outputs\midisag_eval\anticipation"
.\.venv\Scripts\python.exe .\midisag_eval\anticipation.py render .\midisag_eval\stage2c.json --out $a\verse_none
.\.venv-prep\Scripts\python.exe .\midisag_eval\anticipation.py measure .\midisag_eval\stage2c.json --out $a\verse_none
.\.venv\Scripts\python.exe .\midisag_eval\anticipation.py render .\midisag_eval\stage2c.json --out $a\verse_r1 --table $a\verse_none\proposed_table.json --mode ratio
.\.venv-prep\Scripts\python.exe .\midisag_eval\anticipation.py measure .\midisag_eval\stage2c.json --out $a\verse_r1 --table $a\verse_none\proposed_table.json --mode ratio
```

`soulx_anticipation.json` 的 `ratio` 取自第二次 measure 的建議值，送氣塞音改用擦音的比例；`table_s`（V7）是同樣做法的固定毫秒版。

逐字校正（從 V8b 開始，每一輪先量、再唱）：

```powershell
$s = ".\outputs\midisag_eval\stage2c\sources"; $r = ".\outputs\midisag_eval\stage2c\refine"
.\.venv-prep\Scripts\python.exe .\midisag_eval\refine_timing.py measure --beats $s\soulx_beats_V8b.json --vocal $s\V8b_vocal.wav --out $r\L0.json
.\.venv\Scripts\python.exe .\midisag_eval\refine_timing.py build .\midisag_eval\stage2c.json --beats $s\soulx_beats_V8b.json --sung $s\soulx_target_V8b.json --landing $r\L0.json --out $r\R1
# 第 2、3 輪：--sung 改成上一輪的 R<n>.json，--landing 改成量 R<n>.wav 得到的 L<n>.json
```

V8c 是第 2 輪的 `R2.wav` 和 `R2.json`，複製成 `sources\V8c_vocal.wav` 和 `soulx_target_V8c.json` 後，用 `build_2c.py --only V8c` 混音。

各版人聲的唱法用 `style_a.py --config .\midisag_eval\stage2c.json --vocals <人聲檔…> --targets <各自的 SoulX 目標檔…>` 量。節奏用 `timing.py`，參數相同，另外用 `--beats` 指定拍點的來源；V6 要用 V4 的目標檔，因為 V6 的目標檔已經把字提早了。

歌聲轉換（SoulX-Singer-SVC 的程式和 `model-svc.pt` 在 `third_party/SoulX-Singer-SVC`，版本 `81aeb3ae`）：

```powershell
.\.venv-prep\Scripts\python.exe .\midisag_eval\build_svc.py prep .\midisag_eval\stage2c_svc.json      # 切出原唱副歌、音高曲線
.\.venv-prep\Scripts\python.exe .\midisag_eval\build_svc.py lag .\midisag_eval\stage2c_svc.json       # 兩人起音對拍點的位置
.\.venv\Scripts\python.exe .\midisag_eval\build_svc.py warp .\midisag_eval\stage2c_svc.json           # 移動推拉後的錄音
.\.venv-prep\Scripts\python.exe .\midisag_eval\build_svc.py prep .\midisag_eval\stage2c_svc.json      # 再跑一次，補上移動後的版本
.\.venv\Scripts\python.exe .\midisag_eval\build_svc.py convert .\midisag_eval\stage2c_svc.json        # 全部版本（--only 只轉部分）
Copy-Item .\outputs\midisag_eval\stage2c\sources\V8b_vocal.wav .\outputs\midisag_eval\stage2c_svc\sources\
.\.venv\Scripts\python.exe .\midisag_eval\build_2c.py .\midisag_eval\stage2c_svc.json --only S1       # 只混音
# 之後同樣跑 cover.py、measure.py、embed.py（設定檔換成 stage2c_svc.json）
```

SVC 從 `checkpoints/hf-hub` 離線載入 `openai/whisper-base`；那份快取原本缺 `refs/main`，補上後指向快照 `e37978b9…`。

第三階段（`build_2b.py stage3.json midisag mix` 先做出以 V8b 為條件的 MIDI-SAG 伴奏和兩種副歌）：

```powershell
.\.venv\Scripts\python.exe .\midisag_eval\build_2b.py .\midisag_eval\stage3.json midisag mix
C:\Users\alexs\ACE-Step-1.5\.venv\Scripts\python.exe .\midisag_eval\stage3.py .\midisag_eval\stage3.json   # --only、--seeds 只重跑部分
.\.venv-prep\Scripts\python.exe .\midisag_eval\stage3_check.py measure .\midisag_eval\stage3.json
.\.venv\Scripts\python.exe .\midisag_eval\stage3_check.py embed .\midisag_eval\stage3.json
```

`stage3.py` 每一段 repaint 都會用 `.venv-prep` 的 Python 執行 `score_lyrics.py` 辨識候選。

換成 SVC 人聲（R100，RJv 相同）：

```powershell
.\.venv\Scripts\python.exe .\midisag_eval\stage3_svc.py R100 RJv     # 設定檔、人聲的動態和高頻、原伴奏補高頻（呼叫 .venv-audiosr）
.\.venv\Scripts\python.exe .\midisag_eval\build_2b.py .\midisag_eval\stage3_R100.json midisag mix   # 人聲的字和音高沒變時只要 mix
C:\Users\alexs\ACE-Step-1.5\.venv\Scripts\python.exe .\midisag_eval\stage3.py .\midisag_eval\stage3_R100.json
# 之後同樣跑 stage3_check.py measure、embed（設定檔換成 stage3_R100.json）
```

英文 B 的候選：

```powershell
.\.venv\Scripts\python.exe .\midisag_eval\fetch_b_candidates.py          # 試聽片段
.\.venv-prep\Scripts\python.exe .\midisag_eval\check_b_candidates.py     # 分離、Whisper、速度、調、音域，一次載入一個模型
```

`build_2b.py` 的步驟可以分開跑（`vocal`、`midisag`、`synth`、`mix`）。S 組用的 FluidSynth 是 GitHub 上的 [v2.6.3 免安裝版](https://github.com/FluidSynth/fluidsynth/releases/tag/v2.6.3)（`fluidsynth-v2.6.3-win10-x64-cpp11.zip`，SHA256 `5522023a…e0ae3791`），解壓在 `third_party/fluidsynth/v2.6.3`。

三支程式分別在 ACE-Step、`.venv-prep` 和 `.venv` 三個環境執行，原因見 [analysis/README.md](../analysis/README.md)。
