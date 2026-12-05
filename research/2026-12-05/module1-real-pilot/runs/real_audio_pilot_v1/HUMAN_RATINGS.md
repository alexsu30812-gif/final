# 模組一：人工 A/B 核對摘要

已填 16/16 對；明確選 A/B 共 15 對，tie 1 對，uncertain 0 對，未填 0 對。

這是一份使用者提交的評分表，依本次提交按單一評分者摘要。`listener_id` 依原表保留；16對來自4個 clips，且共用音檔，不能當成16位聽眾或16首獨立歌曲。

在明確選 A/B 的題目中，人耳選擇原始自然接續（弱正例）為 **15/15（100.0%）**。人耳判定差不多的 1 對另列，不算成弱正例勝出。

原始填答計數：A=7、B=8、tie=1、uncertain=0、blank=0。

## 七種既有方法與明確人耳選擇的一致率

只比較人耳明確選 A 或 B 的題目；高分代表方法較偏好。模型分數完全相等時給0.5分，並另列次數。人耳tie、uncertain及未填均排除。

| 方法 | 一致分數／明確題數 | 完全同向 | 模型同分 | 反向 |
|---|---:|---:|---:|---:|
| `mean_mlp_low` | 12/15（80.0%） | 12 | 0 | 3 |
| `mean_mlp_no_low` | 6/15（40.0%） | 6 | 0 | 9 |
| `mean_mlp_capacity_low` | 12/15（80.0%） | 12 | 0 | 3 |
| `cross_attention_low` | 11/15（73.3%） | 11 | 0 | 4 |
| `mert_cosine` | 8/15（53.3%） | 8 | 0 | 7 |
| `low_only_logistic` | 13/15（86.7%） | 13 | 0 | 2 |
| `artifact_only_logistic` | 13/15（86.7%） | 13 | 0 | 2 |

## 依負例類型及製作版本檢查

`native_same_clip_gap` 是同曲較後方片段的跳接；`native_half_beat_offset` 是右側偏移半拍。`right_bandlimit` 是右側套用頻帶限制。這些名稱是製作規則，不能保證每一個弱負例都難聽。

| 分組 | 題數 | A/B明確 | 人耳tie | uncertain | 未填 | 明確題中偏好弱正例 |
|---|---:|---:|---:|---:|---:|---:|
| `native_same_clip_gap` | 8 | 7 | 1 | 0 | 0 | 7/7（100.0%） |
| `native_half_beat_offset` | 8 | 8 | 0 | 0 | 0 | 8/8（100.0%） |
| `clean` | 8 | 8 | 0 | 0 | 0 | 8/8（100.0%） |
| `right_bandlimit` | 8 | 7 | 1 | 0 | 0 | 7/7（100.0%） |

各分組的方法一致率（模型完全同分仍給0.5；分母只含人耳明確A/B）：

| 方法 | 同曲跳接 | 半拍偏移 | clean | right_bandlimit |
|---|---:|---:|---:|---:|
| `mean_mlp_low` | 4/7（57.1%） | 8/8（100.0%） | 6/8（75.0%） | 6/7（85.7%） |
| `mean_mlp_no_low` | 4/7（57.1%） | 2/8（25.0%） | 3/8（37.5%） | 3/7（42.9%） |
| `mean_mlp_capacity_low` | 4/7（57.1%） | 8/8（100.0%） | 6/8（75.0%） | 6/7（85.7%） |
| `cross_attention_low` | 5/7（71.4%） | 6/8（75.0%） | 5/8（62.5%） | 6/7（85.7%） |
| `mert_cosine` | 4/7（57.1%） | 4/8（50.0%） | 4/8（50.0%） | 4/7（57.1%） |
| `low_only_logistic` | 6/7（85.7%） | 7/8（87.5%） | 6/8（75.0%） | 7/7（100.0%） |
| `artifact_only_logistic` | 5/7（71.4%） | 8/8（100.0%） | 7/8（87.5%） | 6/7（85.7%） |

## 逐題記錄

完整A/B分數、各方法預測、原始reason與listener_id見 `human_ratings_analysis.json`。

| 題號 | A音檔 | B音檔 | 人耳 | 弱正例位置 | 類型 | 版本 |
|---|---|---|---|---|---|---|
| pair_001 | stim_013.wav | stim_020.wav | B | B | native_same_clip_gap | clean |
| pair_002 | stim_024.wav | stim_020.wav | B | B | native_half_beat_offset | clean |
| pair_003 | stim_006.wav | stim_022.wav | A | A | native_same_clip_gap | right_bandlimit |
| pair_004 | stim_019.wav | stim_006.wav | B | B | native_half_beat_offset | right_bandlimit |
| pair_005 | stim_002.wav | stim_010.wav | B | B | native_same_clip_gap | clean |
| pair_006 | stim_010.wav | stim_004.wav | A | A | native_half_beat_offset | clean |
| pair_007 | stim_015.wav | stim_003.wav | A | A | native_same_clip_gap | right_bandlimit |
| pair_008 | stim_016.wav | stim_015.wav | B | B | native_half_beat_offset | right_bandlimit |
| pair_009 | stim_008.wav | stim_009.wav | A | A | native_same_clip_gap | clean |
| pair_010 | stim_021.wav | stim_008.wav | B | B | native_half_beat_offset | clean |
| pair_011 | stim_007.wav | stim_023.wav | tie | A | native_same_clip_gap | right_bandlimit |
| pair_012 | stim_007.wav | stim_012.wav | A | A | native_half_beat_offset | right_bandlimit |
| pair_013 | stim_005.wav | stim_014.wav | A | A | native_same_clip_gap | clean |
| pair_014 | stim_001.wav | stim_005.wav | B | B | native_half_beat_offset | clean |
| pair_015 | stim_017.wav | stim_011.wav | B | B | native_same_clip_gap | right_bandlimit |
| pair_016 | stim_011.wav | stim_018.wav | A | A | native_half_beat_offset | right_bandlimit |

## 範圍與重跑

- 一份表單、按一位評分者摘要，僅4個test clips；16對共用音檔及來源，不能當16個獨立樣本。
- 這是探索性人工核對，沒有顯著性檢定、信賴區間或正式人耳品質主張。
- 同曲跳接或半拍偏移只是弱負例，仍可能聽起來可接受；偏好自然接續不等於另一段一定難聽。
- 本次人耳tie不進模型一致率分母；模型分數完全相等才算模型tie，對明確A/B決策給0.5分。
- 所有比較重用既有分數，沒有依本表重新訓練、校準或選模，不能據此推論其他歌曲的效果。

程式重新以seed 31核對24個test row的刺激檔名、A/B順序及answer key；確認16個pair_id唯一、24個WAV存在，以及七種方法對應相同test IDs。只讀既有表格與分數，沒有讀取或重新產生音訊，也沒有修改原始CSV。

在final目錄重跑（`--run`可換成相同格式的資料夾）：

```bash
python research/2026-12-04/cross-era-module1/prototype/analyze_ratings.py \
  --run research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_v1
```
