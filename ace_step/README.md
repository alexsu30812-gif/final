# ACE-Step Repaint：在固定副歌前後生成新段落

## 11 月 29 日 Gate 1：〈約定〉四小節新段 → 原副歌 → 四小節新段

時間軸共 51 秒（80 BPM、4/4、E 大調）。中間放 CCMusic〈約定〉的真人副歌：歌手與原伴奏對齊樂譜後的 26.2 秒，從第 27 小節開始。0–12 秒與 38.2–51 秒由 ACE-Step 1.5（turbo）用 Repaint 分兩次生成。歌詞包含兩段新寫的詞和副歌原詞。

| 量測 | 原曲同位置 | seed42 | seed43 |
| --- | --- | --- | --- |
| 副歌與原錄音的差異 | — | 無，逐樣本相同 | 無，逐樣本相同 |
| 副歌前四小節有歌聲 | 有 | 沒有，四個候選都是純伴奏 | 有 |
| 副歌後有歌聲 | 有 | 有 | 有 |
| 進副歌時的音色變化，高於副歌內一般小節線的比例 | 100% | 100% | 100% |
| 進副歌時的音色變化量 | 72.0 | 70.8 | 96.9 |
| 出副歌時的音色變化，高於副歌內一般小節線的比例 | 0% | 12% | 88% |
| 副歌前段的響度（副歌 −16.6 LUFS） | −18.2 LUFS | −17.3 LUFS | −14.7 LUFS |
| 新段調性與拍點 | E 大調；對齊 | E 大調、B 大調；對齊 | 升 F 大調（判定較弱）、B 大調；對齊 |

原曲本身進副歌時音色就變化明顯；seed42 的進副歌接縫和原曲相近，seed43 的兩處接縫都比原曲明顯。

**這次的結果要重跑。**當時 `repaint.py` 沒有指定任務指令，模型收到的是 `GenerationParams` 預設的 text2music 指令（"Fill the audio semantic mask…"），而不是 repaint 的指令。ACE-Step 的 API 伺服器和網頁介面會自動換成任務自己的指令，直接呼叫 Python 函式則不會。11 月 29 日已在 `repaint.py` 補上 `instruction=TASK_INSTRUCTIONS["repaint"]`。上表的接縫和「副歌前沒有歌聲」都可能受影響；副歌逐樣本不變這一點不受影響，因為它來自波形拼接。

[原曲同位置](../outputs/yueding_acestep_gate1/original_song.mp3) · [seed42](../outputs/yueding_acestep_gate1/seed42.mp3) · [seed43](../outputs/yueding_acestep_gate1/seed43.mp3) · [執行紀錄](../outputs/yueding_acestep_gate1/run_manifest.json) · [量測結果](../outputs/yueding_acestep_gate1/check.json)

**耗時與記憶體**（RTX 5070 Ti）：載入 ACE-Step 與 Demucs 共 4.5 秒。每段生成四個候選約 5 秒，加上挑選約 3 秒；一首從來源到輸出 WAV 約 16–17 秒。只生成一個候選時，每段約 2 秒。CUDA 配置峰值 8.9 GiB。

**設定與注意事項**

- 使用 turbo 模型，8 步、shift 3.0、`chunk_mask_mode="explicit"`、`repaint_mode="balanced"`。balanced 模式解碼後會把重畫範圍以外換回原始波形，邊界做 25 ms 交叉淡化。
- 要關掉輸出正規化（`enable_normalization=False`）。預設會把整首峰值調到 −1 dBFS，副歌音量會跟著改變 ±1.6 dB；關掉後副歌與原錄音逐樣本相同。
- 歌詞是整首共用的，模型常把開頭當成前奏而不唱：這次副歌前的八個候選中有五個是純伴奏。因此每段生成四個候選，用 Demucs 分離人聲，挑出人聲與副歌相差 10 dB 以內、音量最接近的一個；每個候選的量測都記在 `run_manifest.json`。

**在 `final` 下重做**

```powershell
.\.venv\Scripts\python.exe .\ace_step\build_source.py
C:\Users\alexs\ACE-Step-1.5\.venv\Scripts\python.exe .\ace_step\repaint.py --seeds 42 43 --candidates 4
.\.venv\Scripts\python.exe .\ace_step\check.py
```

第一行組時間軸，第二行用 ACE-Step 的環境生成，第三行量測並輸出 MP3。依 [主 README](../README.md) 的 Gate 1 規劃，下一步是用 90 或 120 秒的正式時間軸各跑三次。
