# 模組一下一步：真實音訊已接通

2026-12-05晚間：已加入[使用者填答分析](runs/real_audio_pilot_v1/HUMAN_RATINGS.md)。換電腦先讀 [HANDOFF](../../../HANDOFF.md)，目前整體狀態見 [PROGRESS](../../../PROGRESS.md)。

先讀 [RESULTS.md](RESULTS.md)。18個官方TRAIN clips產生108筆真實特徵，4種模型已完成訓練及pilot評估。

**主要結果：**attention這輪沒勝過MLP；只看接點附近波形差分能量的簡單分類器已能達到87.5%的弱標籤配對分數。只有4個test clips，不能當人耳或正式泛化成績。

- [原始summary](runs/real_audio_pilot_v1/summary.json)
- [待人工核對的16對音檔](runs/real_audio_pilot_v1/listening_audit/README.md)
- [完整假設](implement-stage/ASSUMPTIONS.md)與[建置紀錄](implement-stage/BUILD_NOTE.md)
- [上一階段實作計畫](../../2026-12-04/cross-era-module1/IMPLEMENTATION_PLAN.md)

重跑指令（在final中；輸出必須換新目錄）：

```bash
../hw3/.venv/bin/python research/2026-12-04/cross-era-module1/prototype/run_real_pilot.py --manifest ../dataset_A/manifest.csv --model ../hw1/cache/MERT-v1-95M --out research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_new
```

使用既有權重、CPU兩個torch threads，無新模型下載。正式預設仍要求藝人資料；只有本pilot明示使用clip_only_pilot，並以null保留未知藝人。
