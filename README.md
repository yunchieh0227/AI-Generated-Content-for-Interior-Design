# 教室裝潢風格生成（精簡版）

SD1.5 + ControlNet(depth) 本地生成。保留教室原本格局，只換裝潢風格。
筆電跑 Gradio 後端，Xavier 只用 Chromium 瀏覽器連線。

## 精簡了什麼（相比原始版本）

| 項目 | 原版 | 精簡版 | 效果 |
|------|------|--------|------|
| ControlNet | depth + mlsd（2 個） | 只留 depth（1 個） | 下載少 ~1.4GB |
| 前處理器 | MiDaS + MLSD | 只留 MiDaS | 下載/VRAM 更省 |
| 省記憶體 | cpu_offload | cpu_offload + attention/vae slicing | 峰值 VRAM ~3–4GB，**4GB 顯卡也能跑** |

> depth 本來就是主控（保住空間/透視），mlsd 只是輔助直線，拿掉後格局保留幾乎不變。

## 安裝（每台機器一次）

```powershell
conda create -n classroom python=3.10 -y
conda activate classroom
# PyTorch 依 CUDA 版本，範例 CUDA 12.1：
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # 要印 True
pip install -r requirements.txt
```

## 模型下載（各自獨立，不用連別人）

每個人在自己的機器照上面的安裝步驟做即可。**第一次執行 `python app.py` 時，程式會自動從 Hugging Face 下載模型（~5GB）並快取到本機**：

```
C:\Users\<你的帳號>\.cache\huggingface
```

之後再跑就直接用本機快取，不會重複下載。每台機器都是獨立的——不需要連到別人的電腦，也不需要互相複製檔案。

## 執行

```powershell
conda activate classroom
python app.py
```

啟動後顯示 `Running on http://0.0.0.0:7860`。本機先開 `http://localhost:7860` 自測。

## 介面旋鈕怎麼調

| 旋鈕 | 範圍 | 作用 |
|------|------|------|
| 底模 | 3 選 1 | 換生成風格底圖；第一次選到的模型才下載 ~2GB |
| 生成步數 | 10–50 | 越高越精緻但越慢，室內 20–28 通常夠 |
| 深度控制權重 | 0.0–2.0 | **越高越像原本教室格局**。不夠像 → 往上調到 1.3~1.6 |
| 提示遵循度 CFG | 1–15 | 越高風格越強烈；太像原圖沒風格 → 調高，畫面崩 → 調低 |

> 「不夠像原本」就把**深度控制權重往上拉**（這支只靠 depth 維持格局）。
> 「風格不夠強」就把 **CFG 調高**、或深度權重稍微降一點給 AI 發揮空間。

可選底模（都是 SD1.5 系，depth ControlNet 通用）：
- **Realistic Vision 5.1** — 寫實室內效果好（預設）
- **SD 1.5 基礎版** — 最小、通用，乾淨百搭
- **DreamShaper 8** — 風格化、畫面好看

## VRAM 對照（實測級距）

| 顯卡 VRAM | 能否跑 | 備註 |
|-----------|--------|------|
| 8GB+ | ✅ 順 | 可考慮關掉 cpu_offload 改純 GPU 更快 |
| 6GB | ✅ | 預設設定即可 |
| 4GB | ✅ 慢 | 靠 cpu_offload + slicing，生成較慢但能出圖 |
| 無 NVIDIA | ⚠️ 極慢 | 退回 CPU，一張要數分鐘，僅供測試 |

## Xavier 端（不寫程式）

```bash
chromium-browser --kiosk \
  --unsafely-treat-insecure-origin-as-secure=http://<筆電IP>:7860 \
  --user-data-dir=/tmp/chrome-kiosk \
  --app=http://<筆電IP>:7860
```

`<筆電IP>` 用 `ipconfig` 查 IPv4。Windows 需放行防火牆（系統管理員 PowerShell）：

```powershell
New-NetFirewallRule -DisplayName "Gradio7860" -Direction Inbound -LocalPort 7860 -Protocol TCP -Action Allow
```

不想用相機就用介面上的「上傳」，不需要 `--unsafely-treat-insecure-origin-as-secure` 旗標。
