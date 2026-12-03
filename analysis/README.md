# 副歌 B 的分析工具與評估模型

11 月 29 日下載並驗證了以下三類工具：
- 生成流程第 1–4 步的工具：拍點、人聲分離、旋律與歌詞、和弦。
- 第 7 步的兩個備案。
- 第 12 步的評估模型。

分析工具裝在獨立的 `.venv-prep`。SoulX-Singer 前處理指定 torch 2.10，跟 MIDI-SAG 所在的 `.venv`（torch 2.7.1）不相容，所以把環境分開。`.venv-prep` 一樣使用 torch 2.7.1+cu128。評估模型用 `.venv` 裡已經有的 transformers。全部約占 15.6 GB，其中 `.venv-prep` 占 6.3 GB。

## 每一步用什麼

| 步驟 | 工具 | 權重位置 | 環境 |
| --- | --- | --- | --- |
| 1 拍點、重拍、BPM | Beat This!（final0） | `third_party/torch/hub/checkpoints/` | `.venv-prep` |
| 2 人聲分離 | Mel-Band RoFormer karaoke，再接 dereverb（SoulX-Singer 前處理） | `third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess/` | `.venv-prep` |
| 3 音高曲線、音符、歌詞 | RMVPE、ROSVOT＋RWBD、Paraformer（中文）、Whisper large-v2（英文） | 同上；Whisper 在 `%USERPROFILE%\.cache\whisper\` | `.venv-prep` |
| 3 第二套音符轉錄 | GAME 1.0 medium | `third_party/MIDI-SAG/GAME/GAME-1.0-medium/` | `.venv-prep` |
| 3 人工校正 | SoulX-Singer 的 MIDI 編輯器（網頁） | 免安裝 Node.js 在 `third_party/node/` | — |
| 4 和弦 | BTC，large vocabulary | `third_party/BTC-ISMIR19/test/` | `.venv-prep` |
| 7 詞轉曲（備案） | CSL-L2M | `MIDI-SAG_checkpoints/pretrained_CSLL2M.pt` | `.venv-prep` |
| 7 依旋律配和弦 | AccoMontage2（MIDI-SAG 內附） | 不需要另外的權重 | `.venv-prep` |
| 12 音色相似度 | WavLM-SV（`microsoft/wavlm-base-plus-sv`） | `checkpoints/hf-hub/` | `.venv` |
| 12 音樂相似度 | MERT-v1-95M | `checkpoints/hf-hub/` | `.venv` |

Whisper 讀音檔時會呼叫 ffmpeg，ffmpeg 放在 `third_party/ffmpeg/bin/`。

## 驗證結果

[check_tools.py](check_tools.py) 用〈約定〉樂譜 75–135 秒的 60 秒混音測試，混音來源是 CCMusic 的人聲和伴奏分軌，音量照 [build_source.py](../ace_step/build_source.py) 的方式混合。選這段是因為它有樂譜、逐字歌詞和乾人聲，可以直接當標準答案。

| 步驟 | 量到什麼 |
| --- | --- |
| 1 拍點 | BPM 80.0，正確。拍點 F 值 0.954，小節線 F 值 0.974（容許差 70 ms） |
| 2 人聲分離 | 和歌手分軌比較的 SI-SDR：RoFormer 22.1 dB，Hybrid Demucs 15.2 dB |
| 3 歌詞 | Paraformer 的字錯誤率 4.5%：89 字有 4 處不同，其中 2 處是片段開頭被切到的字 |
| 3 音符（以樂譜為準） | 取樂譜每個音的中點比對音高：ROSVOT 對 84%，GAME 對 90.5%。起音容許差 50／100／150 ms 時，音符 F 值為 ROSVOT 0.40／0.61／0.77、GAME 0.32／0.72／0.83 |
| 4 和弦 | 跟人工估計的和弦比：根音 93%、大小三和弦 93%、七和弦 81% |
| 英文歌詞 | Whisper large-v2 正確轉寫 SoulX-Singer 的英文範例 |
| 12 評估模型 | WavLM-SV：同一位歌手前後半段 0.988，對 SoulX 女聲 0.952、男聲 0.689。MERT：同一首歌前後半段 0.987，對〈小手拉大手〉0.915 |

- **去混響這次測不出效果：**CCMusic 的人聲本來就是乾的，去混響前後幾乎一樣，兩者的 SI-SDR 達 59 dB。
- **音符錯在起音時間，不在音高：**
  - ROSVOT 的起音中位數比樂譜早 25 ms，GAME 晚 60 ms，兩者都沒有差八度的錯誤。
  - 歌手本身也沒有完全照譜唱，所以這裡的分數包含歌手自己的偏差。
  - 使用時先量化到 16 分音符格線（80 BPM 一格 188 ms），再用 MIDI 編輯器人工校正。
- **WavLM-SV 對同性別歌手分得不夠開：**它分得出性別，但兩位女聲之間只差 0.04。量音色一致度時，要搭配「同一位歌手」和「不同歌手」兩組基準一起看。
- **GAME 結果每次略有不同：**它的切分用了隨機取樣，每次跑出的音符數會差 1–2 個。
- **耗時與顯存：**各步驟合計約 46 秒，CUDA 配置峰值 12.5 GiB。

## 怎麼執行

以下指令都在 `final` 下用 PowerShell 執行，音檔請用絕對路徑。

```powershell
# 驗證。先跑第一行，第二行會用到它的輸出
.\.venv-prep\Scripts\python.exe .\analysis\check_tools.py
.\.venv\Scripts\python.exe .\analysis\check_eval_models.py

# 1 拍點：輸出 .beats，每行是時間和拍序
$env:TORCH_HOME = "$PWD\third_party\torch"
.\.venv-prep\Scripts\beat_this.exe C:\路徑\歌曲.wav -o C:\路徑\歌曲.beats

# 2–3 人聲分離、音高、歌詞、音符：輸出 SoulX-Singer 的 metadata.json
$env:Path = "$PWD\third_party\ffmpeg\bin;$env:Path"
Push-Location .\third_party\MIDI-SAG\SoulX-Singer
..\..\..\.venv-prep\Scripts\python.exe -m preprocess.pipeline --audio_path C:\路徑\歌曲.wav --save_dir C:\路徑\輸出 --language Mandarin --device cuda
Pop-Location

# 3 GAME
Push-Location .\third_party\MIDI-SAG\GAME
..\..\..\.venv-prep\Scripts\python.exe infer.py extract C:\路徑\人聲.wav -m GAME-1.0-medium\model.pt -l zh --output-formats mid,csv
Pop-Location

# 3 MIDI 編輯器：啟動後開 http://localhost:5173
$env:Path = "$PWD\third_party\node;$env:Path"
Push-Location .\third_party\MIDI-SAG\SoulX-Singer\preprocess\tools\midi_editor
npm run dev
Pop-Location
```

- **SoulX-Singer 前處理：**
  - `metadata.json` 會另外複製一份到輸入音檔旁邊，用同樣的檔名。
  - `--vocal_sep` 是用 `type=bool` 解析的，傳 `False` 也會變成 True。輸入已經是乾人聲時，要從 Python 呼叫 `PreprocessPipeline.run(..., vocal_sep=False)`，寫法見 `check_tools.py`。
  - metadata 和 MIDI 互轉用 `python -m preprocess.tools.midi_parser --meta2midi` 和 `--midi2meta`，見 [SoulX-Singer 前處理說明](../third_party/MIDI-SAG/SoulX-Singer/preprocess/README.md)。
- **BTC：**原本的 `test.py` 在目前的 PyTorch、NumPy、PyYAML 下不能直接跑，請改用 `check_tools.py` 裡的 `btc_chords()`。
- **CSL-L2M 和 AccoMontage2：**指令如下。

```powershell
# CSL-L2M：歌詞檔一行一句，段落前加 <Verse>、<Chorus> 等標記
Push-Location .\third_party\MIDI-SAG\lyrics2melody_new
..\..\..\.venv-prep\Scripts\python.exe generate.py config/CSLL2M.yaml ..\MIDI-SAG_checkpoints\pretrained_CSLL2M.pt C:\路徑\輸出 1 C:\路徑\歌詞.txt
Pop-Location

# AccoMontage2：依旋律 MIDI 配和弦，輸出 MIDI-SAG 用的和弦文字檔
Push-Location .\third_party\MIDI-SAG
..\..\.venv-prep\Scripts\python.exe AccoMontage2\demo_SOME.py --midi_path C:\路徑\旋律.mid --output_dir C:\路徑\輸出 --beat_subdivision 1 --chord_style RANDB --chords_per_bar 1 --key auto
Pop-Location
```

CSL-L2M 試跑 MIDI-SAG 附的範例歌詞，4 秒產生 100 字、139 個音，起音全部落在 16 分音符格線上，但有兩點要注意：
- 調性固定為 C，音域偏低（G2–C4）。MIDI-SAG 的 ComposeFlow 會再用 `pitch_picking.py` 依歌手性別移調。
- MIDI 檔寫成 90 BPM，參考曲的 BPM 另存在 `sample01.json`。

## 換電腦重裝

`third_party`、`checkpoints` 和 `.venv-prep` 都不進 Git，換電腦要照下面重做。

```powershell
$env:UV_CACHE_DIR = "$PWD\third_party\uv-cache"
$uv = ".\third_party\uv\uv.exe"
& $uv venv .venv-prep --python .\third_party\python\cpython-3.10-windows-x86_64-none\python.exe
& $uv pip install --python .\.venv-prep\Scripts\python.exe torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
& $uv pip install --python .\.venv-prep\Scripts\python.exe -r .\analysis\requirements-prep.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
& $uv pip install --python .\.venv\Scripts\python.exe nnAudio==0.3.4   # MERT 的程式一開頭就 import
& $uv pip install --python .\.venv\Scripts\python.exe pedalboard==0.9.26   # 內含 Rubber Band，midisag_eval 移調用

$env:HF_HUB_CACHE = "$PWD\checkpoints\hf-hub"
$hf = ".\third_party\hf-cli\Scripts\hf.exe"
& $hf download Soul-AILab/SoulX-Singer-Preprocess --local-dir .\third_party\MIDI-SAG\MIDI-SAG_checkpoints\SoulX-Singer-Preprocess --exclude "parakeet-tdt-0.6b-v2/*"
& $hf download microsoft/wavlm-base-plus-sv
& $hf download Qwen/Qwen3-8B   # 約 15 GB，midisag_eval/verse_lyrics_llm.py 寫主歌歌詞用
& $hf download m-a-p/MERT-v1-95M --exclude "*_fairseq.pt"
.\.venv-prep\Scripts\gdown.exe 1ylVTiDd_fwif2ISQzn9bxxYSkfEzXjQu -O .\third_party\MIDI-SAG\MIDI-SAG_checkpoints\pretrained_CSLL2M.pt
git clone --depth 1 https://github.com/jayg996/BTC-ISMIR19 .\third_party\BTC-ISMIR19
.\.venv-prep\Scripts\python.exe .\analysis\fetch_models.py   # Beat This!、Whisper large-v2、NLTK 資料
```

歌聲轉換和補高頻（`midisag_eval/build_svc.py`、`bwe.py`、`stage3_svc.py`）另外需要：

```powershell
# SoulX-Singer-SVC：程式取自 Soul-AILab/SoulX-Singer（版本 81aeb3ae），模型 model-svc.pt
& $hf download Soul-AILab/SoulX-Singer model-svc.pt --local-dir .\third_party\SoulX-Singer-SVC\pretrained_models\SoulX-Singer
# AudioSR 用自己的環境：它要 numpy 1.23.5、librosa 0.9.2、transformers 4.30.2
& $uv venv .venv-audiosr --python .\third_party\python\cpython-3.10-windows-x86_64-none\python.exe
& $uv pip install --python .\.venv-audiosr\Scripts\python.exe torch==2.7.1+cu128 torchaudio==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
& $uv pip install --python .\.venv-audiosr\Scripts\python.exe audiosr==0.0.7 --constraint <鎖住上面三個 torch 版本的檔案> --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
& $uv pip install --python .\.venv-audiosr\Scripts\python.exe "setuptools<81" matplotlib   # librosa 0.9.2 要 pkg_resources；AudioSR 會 import matplotlib
```

AudioSR 第一次執行時，把 `haoheliu/audiosr_basic` 下載到 `checkpoints/hf-hub`。SVC 從同一個快取離線載入 `openai/whisper-base`，快取裡要有 `refs/main`。

另外有三樣要手動處理：
- **GAME：**下載 [GAME-1.0-medium.zip](https://github.com/openvpi/GAME/releases/download/v1.0.0/GAME-1.0-medium.zip)，把裡面的 `model.pt` 放進 `third_party/MIDI-SAG/GAME/GAME-1.0-medium/`。
- **Node.js：**把 [node-v26.13.1-win-x64.zip](https://nodejs.org/dist/v26.13.1/node-v26.13.1-win-x64.zip) 解壓縮成 `third_party/node`，再到 MIDI 編輯器的資料夾執行 `npm install`。
- **ffmpeg：**把 [ffmpeg-release-essentials.zip](https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip) 解壓縮成 `third_party/ffmpeg`。

`third_party/downloads/` 留著這三個壓縮檔，確定不需要重裝時可以刪掉。

## 相容性處理

| 問題 | 處理方式 |
| --- | --- |
| Windows 上搭配 NumPy 1.x 時，預設整數是 32 位元，SoulX 的 `vocal_detection.py` 超過 48.7 秒就溢位，產生負的分段時間 | 照 SoulX 的設定用 numpy 2.2.6。GAME 的 requirements 要求 numpy<2，實測 2.2.6 可以跑 |
| opencc 1.1.6 沒有 Windows 版 | CSL-L2M 只用到繁轉簡，改裝相容的 `opencc-python-reimplemented` |
| CSL-L2M 的 `generate.py` 在 Windows 上取到錯的檔名 | 第 525 行改成 `os.path.basename(matches)`。這是唯一直接改到的第三方程式，換電腦要重改 |
| BTC 用了 NumPy 已移除的 `np.float` 等別名，也用了 PyYAML 6 不接受的 `yaml.load` 寫法 | 不改 BTC 原始碼；`btc_chords()` 執行期間暫時補上別名，並自己讀設定檔 |
| SoulX 的英文 ASR 原本是 Parakeet（2.5 GB） | 這份程式已改用 Whisper，所以沒有下載 Parakeet |
| npm 擋下 esbuild 的安裝腳本 | 不影響 `npm run build` 和 `npm run dev` |
