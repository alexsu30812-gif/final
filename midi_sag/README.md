# 從指定副歌 B 產生完整歌曲

## 11 月 29 日〈小手拉大手〉v3：SoulX 改用 melody 模式

v2 的歌聲仍然不自然，原因是 SoulX-Singer 一直用 score 模式執行。score 模式只給音符，`soulxsinger.py` 會把音高曲線直接設成 0，模型只能自己猜音高怎麼動。v3 改用 SoulX 預設的 melody 模式，提供一條像真人的音高曲線。伴奏沿用 v2 的 `backing.wav`，只換人聲，所以兩版的差別只來自歌聲。新程式在 [soulx_melody.py](soulx_melody.py)。

| 改了什麼 | 做法 |
| --- | --- |
| 副歌照原唱的唱法 | 範例標註檔有原唱每個字的實際長度和音高曲線（每秒 50 格），涵蓋整段副歌，`original_melody` 直接取用。標註把最後的延長音（103.4–105.2 秒，C4）標成休止，程式依音高曲線改回「手」的延長音 |
| 主歌的音高曲線依音符產生 | `melody_section` 依原唱量到的數值加顫音（長音 13.5 cents、5.9 Hz）和滑音（35 ms）；樂句開頭從下方滑入，結尾略降 |
| 主歌在氣音聲母處斷開 | 曲線若整句不斷，SoulX 會連「起、走、上、街」的氣音也發聲，字會黏在一起。原唱遇到擦音、塞擦音（ㄐㄑㄒㄓㄔㄕㄗㄘㄙㄈㄏ）時，87% 的字會斷 40 ms；遇到ㄆㄊㄎ約斷 20 ms。程式在這些字照同樣長度斷開 |
| 整段一次唱 | 主歌一次唱完，副歌在原唱標註的換氣處分成兩段，不再一句一句接 |
| 對齊參考聲音 | `zh_prompt.json` 從 0.32 秒開始，SoulX 卻從 0 秒讀音檔，兩者差 320 ms，v2 也有這個問題。`prepare_prompt` 先把音檔剪齊 |
| 補人聲高頻 | SoulX 輸出 24 kHz，12 kHz 以上完全沒有。[mixdown.py](mixdown.py) 的 `excite` 由 5.5–11 kHz 產生泛音，補到原唱的比例（12 kHz 以上占 −35 dB） |

| 量測 | 原唱 | v2 | v3 |
| --- | --- | --- | --- |
| 副歌長音的音高晃動 | 13.5 cents、5.9 Hz | 24.3 cents、3.6 Hz | 15.3 cents、5.9 Hz |
| 副歌音和音之間的滑音（20–80%） | 35 ms | 46 ms | 38 ms |
| 副歌與樂譜的平均音高差 | 8.4 cents | 13.9 cents | 9.9 cents |
| 主歌長音的音高晃動 | — | 33.9 cents、3.7 Hz | 9.8 cents、5.6 Hz |
| 主歌與樂譜的平均音高差 | — | 16.0 cents | 3.6 cents |
| 主歌字與字之間有氣音空隙的比例（原唱以副歌計） | 24% | 27% | 18% |
| 主歌字與字之間的音量下凹（原唱以副歌計） | −4.7 dB | −8.7 dB | −11.2 dB |
| 人聲 12 kHz 以上的能量占比 | −34.5 dB | 幾乎沒有（−117 dB） | 混音時補到 −35 dB |

[v3 成品](../outputs/xiaoshou_mandarin_rnb_v3/song_mix.mp3) · [v3 副歌乾人聲](../outputs/xiaoshou_mandarin_rnb_v3/chorus/vocal.mp3) · [v2 成品](../outputs/xiaoshou_mandarin_rnb_v2/song_mix.mp3) · [混音紀錄](../outputs/xiaoshou_mandarin_rnb_v3/mix_report.json)

兩版的響度都對齊 11 月 28 日版（約 −12 LUFS）。主歌本身的寫法（剪接的詞與旋律、沒對齊拍點的節奏）和段落接縫都還沒處理。

```powershell
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe .\midi_sag\mandarin_rnb.py chorus
.\.venv\Scripts\python.exe .\midi_sag\mandarin_rnb.py song --verse .\outputs\songcomposer_verse\score.json --reuse-backing .\outputs\xiaoshou_mandarin_rnb_v2
.\.venv\Scripts\python.exe .\midi_sag\mixdown.py .\outputs\xiaoshou_mandarin_rnb_v3 --match .\outputs\xiaoshou_mandarin_rnb\song_midi_sag.mp3
```

`mandarin_rnb.py` 預設用 melody 模式，輸出到 `outputs/xiaoshou_mandarin_rnb_v3`。拿掉 `--reuse-backing` 會重新生成 MIDI-SAG 伴奏；加 `--control score` 則回到只給音符的唱法。

## 11 月 29 日〈小手拉大手〉v2

11 月 28 日版聽起來不自然。量測後，音高、速度、拍點和伴奏的和弦大致正確，問題出在人聲音色、混音與時間。v2 沿用同一份曲式、副歌譜與主歌譜，並修改下列五處。

| 11 月 28 日版的問題 | v2 的改法 |
| --- | --- |
| 參考人聲 `zh_target.mp3` 是低音男聲，音域 D3–G#3；旋律在 A3–C5，人聲被拉高近一個八度 | 改用音域相符的 `zh_prompt.mp3`（C4–A4）。`--auto_shift` 會把人聲移到參考音域，造成人聲和伴奏不同調，所以不用 |
| 上游 `mix_audio` 讓乾人聲比伴奏大 6–7 dB，而且沒有空間感 | 新增 [mixdown.py](mixdown.py)。人聲只比伴奏高 2 dB，並加上 EQ、壓縮、殘響和四分音符延遲 |
| 伴奏 2 kHz 以上的能量比真實伴奏少約 10 dB，聽起來悶 | 提示詞拿掉 warm、mellow、soft，改寫 crisp、bright、airy；混音時再補伴奏高頻 |
| 合成人聲比原唱晚到音高：副歌約 60 ms、主歌約 90 ms | 以原唱為準（原唱比標註早 23 ms 到達音高），逐段把人聲往前移，最多 80 ms；拖長到下一段的尾音跟著樂句一起移 |
| 副歌第 8、16 小節旋律唱 C，和弦是 G7，C 和 G7 的 B 相衝 | 這兩小節改成 Gsus4 |

| 量測 | 11 月 28 日版 | v2 |
| --- | --- | --- |
| 人聲與樂譜的平均音高差 | 20 cents | 15.5 cents |
| 音高差超過半個半音的音 | 6% | 2% |
| 人聲到達音高的時間（以標註為零；原唱副歌 −23 ms） | 主歌 +69 ms，副歌 +38 ms | 主歌 −12 ms，副歌 −10～−15 ms |
| 成品 2–5 kHz／6 kHz 以上的能量占比 | −21.8／−28.6 dB | −17.0／−19.5 dB |
| 響度 | −11.8 LUFS | −12.0 LUFS（對齊舊版，比較時不受音量影響） |

[v2 成品](../outputs/xiaoshou_mandarin_rnb_v2/song_mix.mp3) · [同一次生成的上游混音](../outputs/xiaoshou_mandarin_rnb_v2/song_midi_sag.mp3) · [11 月 28 日版](../outputs/xiaoshou_mandarin_rnb/song_midi_sag.mp3) · [混音紀錄](../outputs/xiaoshou_mandarin_rnb_v2/mix_report.json)

尚未處理的問題：

- 段落接縫仍然生硬。上游把各段分開生成後直接相接，段落開頭的音色跳動大於 82–98% 的一般小節線。
- 主歌節奏沒有對齊拍點。SongComposer 的時值有 36% 的字偏離 16 分音符格線 30 ms 以上，前兩句也重複副歌的動機。
- 伴奏照和弦走的程度比舊版低：副歌和弦的 top-1 符合率為 69–75%，舊版是 81–94%。不符合的地方多半是省略根音之類的相容配置，但有兩處 Am7 被彈成 Amaj7。目前只跑了 seed 42。

v2 用下列指令產生。`mandarin_rnb.py` 預設以同一次生成的上游混音當響度基準，最後一行改以 11 月 28 日版為基準，方便兩版比較。[render_sag.py](render_sag.py) 現在會另存純伴奏 `backing.wav`，所以改混音時只要重跑 `mixdown.py`，不必重跑 MIDI-SAG。v3 之後的預設改成 melody 模式並輸出到 v3；要重做 v2 的唱法，前兩行加上 `--control score --out .\outputs\xiaoshou_mandarin_rnb_v2`。參考聲音現在會先對齊，所以結果不會和 v2 完全相同。

```powershell
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe .\midi_sag\mandarin_rnb.py chorus
.\.venv\Scripts\python.exe .\midi_sag\mandarin_rnb.py song --verse .\outputs\songcomposer_verse\score.json
.\.venv\Scripts\python.exe .\midi_sag\mixdown.py .\outputs\xiaoshou_mandarin_rnb_v2 --match .\outputs\xiaoshou_mandarin_rnb\song_midi_sag.mp3
```

## 11 月 28 日的中文 R&B 試作

**〈小手拉大手〉** 用作者隨附的副歌旋律譜定音高和時間，並用人聲標註校對歌詞。一共 74 個字、79 個音，末字延到下一小節。SongComposer 讀取副歌的三個詞曲樂句，續寫三組候選。試作從其中兩組挑出四個完整詞句，保留詞、音高及句內時值比例，每句配置兩小節。SoulX-Singer 使用同一段官方較低音域中文參考音訊 `zh_target.mp3` 唱主歌和副歌。MIDI-SAG 依分段配器提示、拍點與七和弦編曲。這次以半拍律動、電鋼琴與溫暖貝斯表現華語 R&B。

[完整歌曲 MP3](../outputs/xiaoshou_mandarin_rnb/song_midi_sag.mp3) · [生成的主歌詞譜與選句紀錄](../outputs/songcomposer_verse/provenance.json) · [副歌乾人聲 MP3](../outputs/xiaoshou_mandarin_rnb/chorus/vocal.mp3) · [曲式與配器提示](../outputs/xiaoshou_mandarin_rnb/plan.json)

逐音比對來源 MIDI，送唱的 79 個音高與起拍全部吻合。用 pYIN 量合成乾人聲，77 個音的中段音高與標註差在半個半音以內，整體演唱約慢 40 毫秒。歌曲採前奏、八小節新主歌、完整副歌、間奏、再現副歌、尾奏的順序。

**〈約定〉** 使用 CCMusic 的人聲、原伴奏與 MusicXML 樂譜。兩條原始音軌各自對齊譜面，取同一段 26.20 秒的真人演唱。A 配資料集原伴奏，B 配 MIDI-SAG 生成的 R&B 伴奏。兩版使用同一份人聲、音量與淡入淡出，伴奏各自對齊至相同響度後再混音。和弦由原伴奏估計。[A 原伴奏](../outputs/yueding_rnb/A_original.mp3) · [B 生成伴奏](../outputs/yueding_rnb/B_midi_sag_rnb.mp3) · [CCMusic 公開範例](https://zenodo.org/records/5676893)

兩版〈約定〉的 MP3 解碼長度均為 26.20 秒，原伴奏版為 −16.79 LUFS，生成伴奏版為 −16.82 LUFS。[混音與播放驗證](../outputs/yueding_rnb/manifest.json)

在 `final` 下用 PowerShell 重做這輪試作。前兩行 SongComposer 指令分別用既有模型重建候選、依本次保存的選句產生主歌譜。若沿用現有候選與詞譜，可直接從重唱副歌開始。11 月 29 日起，`mandarin_rnb.py` 這兩行會產生 v2；11 月 28 日版的程式快照放在本機的 `outputs/xiaoshou_mandarin_rnb/code_v1/`（`outputs` 不進 Git）。

```powershell
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe .\midi_sag\songcomposer_verse.py
.\.venv\Scripts\python.exe .\midi_sag\songcomposer_verse.py --selection .\outputs\songcomposer_verse\phrase_selection.json
.\.venv\Scripts\python.exe .\midi_sag\mandarin_rnb.py chorus
.\.venv\Scripts\python.exe .\midi_sag\mandarin_rnb.py song --verse .\outputs\songcomposer_verse\score.json
.\.venv\Scripts\python.exe .\midi_sag\yueding_ab.py render
```

### 11 月 27 日英文主歌 baseline

在 `final` 的 PowerShell 執行。這條固定曲式 baseline 接受副歌錄音，保留兩次 B，為其餘唱段產生英文譜詞，交給 SoulX-Singer 唱出人聲，再由 MIDI-SAG 的 full_song 模式生成伴奏。可以分開試聽人聲、譜面伴奏版與模型編曲版。

### 本機環境

這台 Windows 電腦使用 RTX 5070 Ti（約 16 GB 顯存）、專案專用 Python 3.10.22、PyTorch／torchaudio 2.7.1+cu128，以及作者修改的 diffusers 0.31.0。直接執行 `.venv\Scripts\python.exe` 即可。歌聲使用 SoulX-Singer，混音輸入使用 Hybrid Demucs 分離人聲，MIDI-SAG 使用 RMVPE、旋律編碼器、MuseControlLite 的六個 adapter／條件權重及 Stable Audio Open 1.0。公開權重在 `third_party`，基底模型在 `checkpoints/hf-hub`。此機已取得模型；斷網使用時可先在 PowerShell 設 `$env:HF_HUB_OFFLINE="1"`。

### 2026-11-27 實跑成品

從作者範例〈小手拉大手〉73.846 秒處取 8 小節乾人聲，保留原來的中文副歌。SoulX-Singer 唱兩段英文主歌和橋段，MIDI-SAG 依全曲人聲、MIDI 拍點、和弦與段落提示產生伴奏。成品為 130 BPM、C 大調、44 小節，44.1 kHz 雙聲道，全長 **81.23 秒**。兩次副歌位於 **22.15–36.92 秒**及 **59.08–73.85 秒**；在人聲軌逐樣本比對，兩處都與來源片段相同。

MIDI-SAG 七段各跑 50 步，伴奏渲染及混音共 130.75 秒，PyTorch 記錄峰值配置顯存 10.58 GiB。此時間僅計 MIDI-SAG 階段。實驗紀錄保存在同一個輸出目錄。[完整歌曲](../outputs/chorus_B_demo/song_midi_sag.wav) · [相同人聲的譜面伴奏版](../outputs/chorus_B_demo/song_score.wav) · [人聲軌](../outputs/chorus_B_demo/vocal.wav) · [執行紀錄](../outputs/chorus_B_demo/run_manifest.json)

### 跑自己的歌

```powershell
# 作者範例：從〈小手拉大手〉的副歌標註處取八小節
.\.venv\Scripts\python.exe .\midi_sag\chorus_to_song.py --demo

# 自己剪好的副歌 WAV 或 MP3，第一拍對齊第一個重拍。混音檔會先分離人聲
.\.venv\Scripts\python.exe .\midi_sag\chorus_to_song.py --audio ".\local_assets\chorus_B.wav" --bpm 80 --bars 8

# 若給整首檔案，--start 指定副歌第一個重拍（秒）。若給乾人聲，再加 --dry
.\.venv\Scripts\python.exe .\midi_sag\chorus_to_song.py --audio ".\local_assets\song_B.wav" --start 48 --bpm 80 --bars 8 --key Am --style "R&B, Rhodes piano, laid-back drums and warm bass"
```

每次執行會建立新的 `outputs/chorus_時間戳/`。固定曲式為前奏、主歌一、B、主歌二、橋段、B、尾奏。`plan.json` 記錄各段起點、調性、速度與歌詞。`vocal.mid` 和 `chords.lab` 可檢查新段落的譜及每小節和弦。`vocal.wav` 包含 SoulX-Singer 的新唱段及 B 的人聲。若 B 是混音，程式會將取樣率對齊至 44.1 kHz 的原副歌混音貼回兩個保留區。若 B 是乾人聲，兩次 B 皆配上新伴奏。

**先聽人聲與結構**可以加 `--backing score`，成品為 `song_score.wav`（伴奏由程式合成）。**聽 MIDI-SAG 編曲**使用預設模式，成品為 `song_midi_sag.wav`。若已經產出人聲，跑以下指令可沿用同一份人聲、和弦和曲式，只重做 MIDI-SAG 伴奏。

```powershell
.\.venv\Scripts\python.exe .\midi_sag\render_sag.py ".\outputs\填入本次執行的資料夾名稱"
```

**第一次使用基底模型**請在 Hugging Face 模型頁登入，閱讀並接受存取條款。到 Access Tokens 建立 Read token，在本機 PowerShell 執行下列指令，於隱藏提示中貼上 token。登入使用一般 Hugging Face 帳號快取，模型檔預設放在 `final/checkpoints/hf-hub`。[模型授權頁](https://huggingface.co/stabilityai/stable-audio-open-1.0) · [建立 token](https://huggingface.co/settings/tokens)

```powershell
.\third_party\hf-cli\Scripts\hf.exe auth login
```

目前這個入口假設固定速度、4/4、整小節裁切。只給副歌片段也能執行，程式會用長度猜測小節數及 BPM；清唱的半速／倍速有歧義，正式實驗應指定已核對的速度與小節數。有弱起時需在第一個音前保留小節起點。未提供 `--key` 時從主唱音高估調。新段落使用固定曲式、依 B 音高及和聲規則寫旋律、官方英文參考音色和內建示範詞。可用 `--lyrics .\詞.txt` 換成十行英文詞（主歌一、二各四行，橋段兩行，每行對應兩小節及 3–10 個詞）。`--style` 影響 MIDI-SAG 編曲提示；自動曲式選擇與歌手 A 的個人化作曲仍屬後續實驗。

## 先前的模型閱讀筆記

下方為 2026-11-27 的上游閱讀筆記與原始 Linux 試跑規劃。本機 Windows 入口及輸出見上方。[MIDI-SAG 原始碼](https://github.com/fundwotsai2001/MIDI-SAG) · [MuseControlLite](https://github.com/fundwotsai2001/MuseControlLite) · [論文](https://arxiv.org/abs/2602.22029)

## 它做什麼

輸入人聲音訊與人聲 MIDI，輸出伴奏 WAV，並與人聲混音。底層是 Stable Audio Open 1.0 加 MuseControlLite adapter。條件有四種：

| 條件 | 來源 |
| --- | --- |
| 和弦 | 和弦檔（`start end chord`，秒），預設由 AccoMontage2 依 `CHORD_STYLE` 產生 |
| 旋律 | **人聲音訊**經 RMVPE 抽 F0，不是讀 MIDI |
| 節奏 | ground-truth 模式從 MIDI 的第一個 tempo 由 t = 0 起排拍點（假設 4/4、固定速度） |
| 段落 | `STRUCTURE_STARTS`／`STRUCTURE_TAGS`，每段可有不同文字提示 |

每段生成約 47.55 秒；`full_song` 模式把各段接起來，下一段以前一段生成的伴奏作為音訊參考。

## 對照 baseline 投影片（`baseline_tryout_report_fixed.pptx`）

1. **第 9 頁選項 C 需要修正。** 投影片寫 MuseControlLite 支援 melody + in/outpainting。MuseControlLite README 雖然列出 audio inpainting／outpainting，但同時寫明 audio condition 的 adapter **尚未釋出**。MIDI-SAG 的遮罩設定預設關閉，也沒有開放給使用者。所以目前**不能用它鎖住 B 副歌的原音訊再補前後段**。
2. **MIDI-SAG 幾乎就是第 9 頁選項 A 的現成版本。** 選項 A 是 SoulX-Singer 人聲 + MuseControlLite 伴奏再混音，MIDI-SAG 的 ComposeFlow 模式正是這條鏈。選項 A 投影片列的缺點是「3 個模型 + 混音，工作量最大」，MIDI-SAG 已經把串接做好了。
3. **可以給選項 B 當 guide。** 選項 B 是把規劃好的 MIDI 合成粗略 guide，再交給 ACE-Step 重生。MIDI-SAG 的伴奏比純合成器 guide 更接近真實編曲，可以比較兩種 guide 的效果。
4. **第 8 頁 Route 2 的「A chords」可以直接餵進去。** 把我們的和弦規劃（含和弦選位的零格／一格修改）寫成和弦檔，放在 `CHORD_PATH`，略過 AccoMontage2 那一步。腳本沒有內建這個開關，要自己改，見下方步驟 3。AccoMontage2 的 `RANDB` 風格可以當「不看 A 草稿」的對照組。
5. **副歌人聲可沿用 baseline 的 Demucs `vocals.wav`。** 旋律條件讀人聲音訊，所以伴奏會跟著 B 的真實唱法走。新段落也需要人聲音訊，要先用 SoulX-Singer 或導唱產生。
6. **第 4 頁的兩個問題，可以試 MIDI-SAG 附帶的工具。**
   - pYIN 還有一個八度錯誤：可改試 GAME 做人聲轉 MIDI。
   - allin1 把速度判成兩倍（158 vs 80）：可改試 Singing-Vocal-Beat-Tracking，它能設定 `MIN_BPM`／`MAX_BPM`。

   這兩個工具都還沒有驗證過。
7. **`STRUCTURE_STARTS`／`STRUCTURE_TAGS` 和 `plan.json` 的段落表是同一件事。** 段落從小節換算成秒就能直接用，固定曲式和自動規劃兩組都能用它渲染。

## 已知風險

- 腳本裡寫死了作者機器上的路徑（`/data/home/fundwotsai/...`），出現在 `MuseControlLite_inference_continuation.py` 和 `inference_ComposeFlow.sh`，需要手動改。
- 只能在 CUDA 上跑（程式到處呼叫 `.cuda()`），repo 沒寫 VRAM 需求。
- Stable Audio Open 是 gated 模型：需要 Hugging Face 帳號，在模型頁同意條款，再 `huggingface-cli login`。
- ground-truth 模式的拍點從 t = 0 開始。人聲 MIDI 與音訊**要從第一個重拍開始裁切**，MIDI 要寫入正確的 tempo，否則預設 120 BPM。
- 在讀過的程式裡，段與段之間只看到直接串接（`torch.cat`），沒看到 crossfade，接縫要實測。
- MuseControlLite 公開的權重以 MTG-Jamendo 器樂為主；MIDI-SAG 自己的訓練資料沒有讀到。R&B 風格好不好要實測。
- `install.sh` 用 Python 3.9、torch 2.5.1，而且沒有指定 CUDA 版本的 index URL。如果 GPU 是 RTX 50 系列，torch 2.5.1 很可能不支援，需要換成新版 torch，再確認其他套件相容。

## 在 GPU 電腦上試跑

```bash
# 0. 放在本 repo 之外，或放在已被 .gitignore 排除的 third_party/
git clone https://github.com/fundwotsai2001/MIDI-SAG.git third_party/MIDI-SAG
cd third_party/MIDI-SAG
conda create -n midi-sag python=3.9 -y && conda activate midi-sag
./install.sh                      # 會下載 RMVPE、GAME、MuseControlLite、SoulX-Singer 權重
huggingface-cli login             # 先在 stabilityai/stable-audio-open-1.0 頁面同意條款

# 1. 找出並改掉寫死的路徑
grep -rn "/data/home/fundwotsai" --include=*.py --include=*.sh .
ls MIDI-SAG_checkpoints           # 確認 rmvpe_model.pt 的實際位置，與腳本一致
```

1. **先跑原作者範例**（`inference_gt_MIDI-SAG.sh`，`MODE="47s"`）。記錄耗時與 VRAM 峰值（另開視窗跑 `nvidia-smi --query-gpu=memory.used --format=csv -l 1`），並試聽。
2. **換成我們的 B 副歌。** `VOCAL_AUDIO_PATH` 用 Demucs 的 `vocals.wav`，`VOCAL_MIDI_PATH` 用 pYIN 或 GAME 轉出的 MIDI，tempo 設成 80。兩者都從副歌第一個重拍開始裁切。先跑 `MODE="47s"`。
3. **換成我們自己的和弦。** 用本資料夾的 `chords_to_lab.py` 產生和弦檔，覆蓋到腳本的 `CHORD_PATH`（`$OUTPUT_DIR/Harmonization_results/btc_txt/${SONG_NAME}_chord_gen.txt`）。再把腳本中呼叫 `AccoMontage2/demo_SOME.py` 的步驟註解掉，避免檔案被覆寫。
   ```bash
   python chords_to_lab.py --bpm 80 C:maj A:min F:maj G:maj C:maj D:min7 F:maj G:maj -o chord_gen.txt
   ```
4. **每次記錄：**
   - 伴奏有沒有照和弦走：用和弦辨識對照和弦檔。
   - 拍點有沒有對齊。
   - 人聲和伴奏融不融合。
   - 耗時。
   - 失敗原因。

   填進 `run_manifest.json`，格式見主 README。

如果步驟 3 可行，Route 2 的和弦規劃就能直接產生可聽的音訊，也可以和 ACE-Step repaint（Route 1）用同一組 B 比較。
