# osuTool：osu! stream 參數分析（Wooting 80HE）

錄下你打 stream 時每顆鍵的實際按壓深度，再用同一份錄音模擬約兩千組
「觸發點 / RT 按下 / RT 放開 / Continuous RT」設定，找出最穩的參數。

工具只讀取鍵盤資料，不碰 osu! 本身，也不會改 Wootility 的設定。

## Windows 安裝

1. 安裝 Python 3.10 以上（安裝時勾選 *Add to PATH*）。
2. 把整個 `osuTool` 資料夾複製到 Windows，在資料夾裡開 PowerShell：
   ```
   pip install -r requirements.txt
   ```
3. 確認有 Wooting Analog SDK（安裝 Wootility 時通常會一起裝）。
   如果下一步找不到 DLL：到 <https://github.com/WootingKb/wooting-analog-sdk/releases>
   下載 Windows 版，把 `wooting_analog_wrapper.dll` 放進 `osuTool` 資料夾。

## 使用方式

**第一步：檢查鍵盤**

```
python -m osutool probe
```

會列出嘗試載入的 DLL、偵測到的裝置數，並即時顯示 V/B 的深度。
請確認：壓到底時數值接近 1.0（約 4.0mm）；方塊 ■ 亮起的位置大約在你設定的觸發點。

**第二步：錄製 + 分析**

```
python -m osutool record --bpm 220 --seconds 20
python -m osutool record --bpm 240 --seconds 20
```

- 先聽 8 個預備拍，接著用 V/B 交替跟著節拍器打 1/4 stream。
- 錄完會自動分析，錄製檔存在 `recordings/`。
- 錄製期間請保持 Wootility 的設定不變（預設當作 0.8 / 0.2 / 0.2）。
  設定不同時加上 `--current 觸發點,RT按下,RT放開`，例如 `--current 0.6,0.15,0.15`。

**重新分析舊的錄製檔**

```
python -m osutool analyze recordings\20261021_203000_220bpm.npz --save-report report.txt
```

## 報告怎麼看

| 區塊 | 意思 |
|---|---|
| 模型驗證 | 用你目前的設定模擬，和鍵盤**實際送出**的按鍵比對。吻合度應該 > 90%，否則後面的推薦不可靠。也會自動判斷你目前有沒有開 CRT。 |
| 你的手指動作 | 每下壓多深、抬多高、抬起量多少。**最小 5% 的抬起量**決定 RT 放開靈敏度的上限。 |
| 最穩的設定 | 依「抖動 + 漏打/多打」排序，並和相鄰設定平均，避免推薦剛好運氣好的組合。 |
| 各參數影響 | 每個參數單獨變化時最好能到多少分，可以看出哪個參數對你影響最大。 |
| 前段 / 中段 / 後段 | 看疲勞後抬起量是否變小、漏打是否變多。 |

名詞：**漏**＝該打沒觸發；**多**＝誤觸多打；**抖動**＝相鄰兩下間隔的標準差（ms，越小越穩）；
**UR**＝相對節拍器的誤差 ×10，和 osu! 的 UR 同概念（已扣掉音訊延遲）。

## 建議的使用方式

- 每個 BPM 錄 2～3 次，看推薦是否一致；只錄一次容易受當下狀態影響。
- 把推薦設定填進 Wootility 後再錄一次，確認實際效果。
- 如果目前設定和最佳設定分數差很小，代表瓶頸在手指節奏，練習會比調參數有效。

## 進階參數

- `--mm-per-unit 4.0`：SDK 數值 1.0 對應幾 mm。模型驗證若顯示實測觸發深度和設定差很多，報告會建議新的值。
- `--step 0.05`：搜尋更細的間距（較慢）。
- `--crt on|off`：手動指定目前是否開 CRT（預設自動判斷）。
- `--rate 2000`：錄製時的讀取頻率。

## 開發（不需要鍵盤）

```
python -m osutool mock --bpm 220 --out mock.npz   # 產生模擬錄製檔
python -m osutool analyze mock.npz
python -m pytest tests
```

## 已知限制

- RT 模型是依 Wootility 的行為推導的，所以才需要「模型驗證」這一步確認。
- 節拍器有音訊延遲，絕對偏移僅供參考；抖動和漏打不受影響。
- 節拍器練習和實際譜面（讀譜、跳躍）不同，結果代表「純 stream」的狀況。
