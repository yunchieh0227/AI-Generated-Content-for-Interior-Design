import torch
import numpy as np
import gradio as gr
from PIL import Image
from diffusers import (
    StableDiffusionControlNetPipeline,
    StableDiffusionControlNetInpaintPipeline,
    ControlNetModel,
    UniPCMultistepScheduler,
    AutoencoderKL,
)
from controlnet_aux import MidasDetector, MLSDdetector, CannyDetector

# ---------- 裝置設定 ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
print(f"[info] device={device}, dtype={dtype}")

# ---------- 控制類型（可現場切換比較效果）----------
# depth：保空間/透視/格局，換裝潢最自由
# mlsd ：只抓牆/窗/門/天花的直線結構，忽略雜物（室內推薦）
# canny：最硬，連現有雜物的邊緣都會鎖住
CONTROLS = {
    "深度 Depth（保空間透視・換裝潢最自由）": "depth",
    "結構線 MLSD（保牆窗門結構・室內推薦）": "mlsd",
    "邊緣 Canny（最硬・連雜物都鎖住）": "canny",
}
CONTROLNETS = {
    "depth": "lllyasviel/control_v11f1p_sd15_depth",
    "mlsd": "lllyasviel/control_v11p_sd15_mlsd",
    "canny": "lllyasviel/control_v11p_sd15_canny",
    "inpaint": "lllyasviel/control_v11p_sd15_inpaint",  # 局部重建專用：最會長新東西
}

# 局部修改分頁可選的控制方式（inpaint 為預設・最會長新東西）
INPAINT_CONTROLS = {
    "局部重建（最會長新東西・推薦）": "inpaint",
    "深度 Depth（保空間透視・換內容）": "depth",
    "結構線 MLSD（保牆窗門結構）": "mlsd",
    "邊緣 Canny（最硬・保原邊界）": "canny",
}

# ---------- 控制圖前處理器（依需要載入並快取）----------
_detectors = {}

def get_detector(control_type):
    if control_type in _detectors:
        return _detectors[control_type]
    if control_type == "depth":
        det = MidasDetector.from_pretrained("lllyasviel/Annotators")
    elif control_type == "mlsd":
        det = MLSDdetector.from_pretrained("lllyasviel/Annotators")
    elif control_type == "canny":
        det = CannyDetector()  # 純 cv2，不用下載權重
    else:
        raise ValueError(f"unknown control_type: {control_type}")
    _detectors[control_type] = det
    return det

# ---------- 可選底模（都是 SD1.5 系，ControlNet 通用）----------
# 第一次選到某個模型時才會下載它（~2GB/個），沒選到的不會下載。
MODELS = {
    "Realistic Vision 5.1（寫實室內・預設）": "SG161222/Realistic_Vision_V5.1_noVAE",
    "SD 1.5 基礎版（最小・通用）": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "DreamShaper 8（風格化・好看）": "Lykon/dreamshaper-8",
}
_VAE_ID = "stabilityai/sd-vae-ft-mse"

def _optimize(pipe):
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    if device == "cuda":
        try:
            pipe.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
        pipe.enable_attention_slicing()
        pipe.enable_vae_slicing()
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    return pipe

# ---------- 依需要載入並快取 pipeline（key=底模+控制類型）----------
_pipes = {}

def get_pipe(model_key, control_type):
    key = (model_key, control_type)
    if key in _pipes:
        return _pipes[key]
    print(f"[info] loading pipe: {model_key} + {control_type}")
    controlnet = ControlNetModel.from_pretrained(CONTROLNETS[control_type], torch_dtype=dtype)
    vae = AutoencoderKL.from_pretrained(_VAE_ID, torch_dtype=dtype)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        MODELS[model_key],
        controlnet=controlnet,
        vae=vae,
        torch_dtype=dtype,
        safety_checker=None,
    )
    _pipes[key] = _optimize(pipe)
    return _pipes[key]

# ---------- 局部修改 inpaint pipeline（key=底模+控制類型）----------
_inpaint_pipes = {}

def get_inpaint_pipe(model_key, control_type):
    key = (model_key, control_type)
    if key in _inpaint_pipes:
        return _inpaint_pipes[key]
    print(f"[info] loading inpaint pipe: {model_key} + {control_type}")
    controlnet = ControlNetModel.from_pretrained(CONTROLNETS[control_type], torch_dtype=dtype)
    vae = AutoencoderKL.from_pretrained(_VAE_ID, torch_dtype=dtype)
    pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
        MODELS[model_key],
        controlnet=controlnet,
        vae=vae,
        torch_dtype=dtype,
        safety_checker=None,
    )
    _inpaint_pipes[key] = _optimize(pipe)
    return _inpaint_pipes[key]

# ---------- 風格 prompt ----------
STYLES = {
    "北歐風 Scandinavian": "scandinavian style interior, light oak wood, white walls, minimal furniture, soft natural light, cozy",
    "工業風 Industrial": "industrial style interior, exposed brick wall, black metal fixtures, concrete floor, edison bulb lighting",
    "日式極簡 Japanese minimalist": "japanese minimalist interior, warm wood tones, paper screen, low furniture, clean serene atmosphere",
    "現代簡約 Modern minimalist": "modern minimalist interior, clean lines, neutral palette, sleek furniture, uncluttered, elegant",
    "奶油風 Cream warm": "cream style interior, warm beige tones, soft rounded furniture, cozy minimal, gentle diffused lighting",
    "侘寂風 Wabi-sabi": "wabi-sabi interior, raw natural materials, earthy muted tones, textured plaster walls, imperfect organic, calm",
    "綠植自然 Botanical": "biophilic interior, lots of indoor plants, natural wood, greenery, fresh airy, bright sunlight",
    "未來科技 Futuristic": "futuristic high-tech interior, sleek glossy surfaces, ambient LED strip lighting, white and chrome, sci-fi minimal",
    "文青咖啡廳 Cozy cafe": "cozy cafe style interior, warm wood, bookshelves, vintage lamps, plants, relaxed artistic atmosphere",
}
NEG = "lowres, blurry, distorted, deformed, watermark, text, signature, cluttered, messy, ugly, bad anatomy"
_QUALITY = ", interior design, high quality, highly detailed, photorealistic"

# ---------- 全圖風格生成 ----------
def _build_map(image, control_type, canny_low, canny_high):
    image = image.convert("RGB").resize((512, 512))
    det = get_detector(control_type)
    if control_type == "canny":
        return det(image, low_threshold=int(canny_low), high_threshold=int(canny_high))
    return det(image)

def generate(image, model_key, control_key, style_key, steps, ctrl_w, guidance, seed,
             canny_low, canny_high):
    if image is None:
        return None, None
    control_type = CONTROLS[control_key]
    pipe = get_pipe(model_key, control_type)
    ctrl_map = _build_map(image, control_type, canny_low, canny_high)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    prompt = STYLES[style_key] + _QUALITY
    out = pipe(
        prompt=prompt,
        negative_prompt=NEG,
        image=ctrl_map,
        controlnet_conditioning_scale=float(ctrl_w),
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        generator=gen,
    ).images[0]
    return out, ctrl_map

def generate_all(image, model_key, control_key, steps, ctrl_w, guidance, seed,
                 canny_low, canny_high):
    if image is None:
        return []
    return [
        generate(image, model_key, control_key, k, steps, ctrl_w, guidance, seed,
                 canny_low, canny_high)[0]
        for k in STYLES
    ]

# ---------- 局部修改 inpaint ----------
def make_inpaint_condition(image, mask):
    """inpaint ControlNet 的控制圖：原圖把遮罩區挖空（設為 -1）。"""
    img = np.array(image.convert("RGB")).astype(np.float32) / 255.0
    m = np.array(mask.convert("L")).astype(np.float32) / 255.0
    img[m > 0.5] = -1.0  # 標記為待重建像素
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)

def _blank_masked(ctrl_img, mask):
    """把控制圖在遮罩區挖空，避免 controlnet 鎖住舊結構、長不出新東西。"""
    arr = np.array(ctrl_img.convert("RGB"))
    m = np.array(mask.convert("L").resize(ctrl_img.size)) > 127
    arr[m] = 0
    return Image.fromarray(arr)

def _extract_mask(editor_value):
    """從 ImageEditor 取出底圖與遮罩（塗到的地方為白）。"""
    if editor_value is None:
        return None, None
    bg = editor_value.get("background")
    if bg is None:
        return None, None
    bg = bg.convert("RGB")
    mask = None
    for layer in (editor_value.get("layers") or []):
        a = np.array(layer.convert("RGBA"))[:, :, 3]  # 用畫筆圖層的 alpha 當遮罩
        mask = a if mask is None else np.maximum(mask, a)
    if mask is None or mask.max() == 0:
        return bg, None  # 沒圈任何東西
    mask_img = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    return bg, mask_img

def inpaint(editor_value, region_prompt, model_key, control_key, steps, ctrl_w,
            guidance, strength, seed, canny_low, canny_high):
    base, mask = _extract_mask(editor_value)
    if base is None:
        raise gr.Error("請先上傳或拍一張照片")
    if mask is None:
        raise gr.Error("請用筆刷把要修改的區域塗起來")
    if not (region_prompt or "").strip():
        raise gr.Error("請輸入要換成什麼（例如：a wooden bookshelf）")
    base = base.resize((512, 512))
    mask = mask.resize((512, 512))
    control_type = INPAINT_CONTROLS[control_key]
    pipe = get_inpaint_pipe(model_key, control_type)
    if control_type == "inpaint":
        ctrl_image = make_inpaint_condition(base, mask)
    else:
        # 其他控制：把遮罩區挖空，才不會鎖住舊結構
        ctrl_image = _blank_masked(_build_map(base, control_type, canny_low, canny_high), mask)
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    out = pipe(
        prompt=region_prompt.strip() + _QUALITY,
        negative_prompt=NEG,
        image=base,
        mask_image=mask,
        control_image=ctrl_image,
        controlnet_conditioning_scale=float(ctrl_w),
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        strength=float(strength),
        generator=gen,
    ).images[0]
    return out, mask

# ---------- Gradio 介面 ----------
with gr.Blocks(title="教室裝潢風格生成") as demo:
    gr.Markdown("## 教室裝潢風格生成\n用相機拍 / 上傳一張教室照片，整體換風格或局部修改某個區域。")

    with gr.Tabs():
        # ===== 分頁一：整體風格生成 =====
        with gr.Tab("整體風格生成"):
            with gr.Row():
                with gr.Column():
                    inp = gr.Image(sources=["webcam", "upload"], type="pil", label="教室照片")
                    model = gr.Dropdown(list(MODELS.keys()), value=list(MODELS.keys())[0],
                                        label="底模（第一次選到才下載）")
                    control = gr.Dropdown(list(CONTROLS.keys()), value=list(CONTROLS.keys())[1],
                                          label="控制類型（保結構的方式）")
                    style = gr.Dropdown(list(STYLES.keys()), value=list(STYLES.keys())[0],
                                        label="風格")
                    steps = gr.Slider(10, 50, value=22, step=1, label="生成步數（越高越精緻但越慢）")
                    ctrl_w = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="控制強度（越高越貼近原圖結構）")
                    guidance = gr.Slider(1.0, 15.0, value=7.0, step=0.5, label="提示遵循度 CFG（越高風格越強烈）")
                    seed = gr.Number(value=42, label="隨機種子", precision=0)
                    with gr.Accordion("Canny 邊緣參數（只在選 Canny 時生效）", open=False):
                        canny_low = gr.Slider(0, 255, value=100, step=1, label="低門檻（越高邊越少）")
                        canny_high = gr.Slider(0, 255, value=200, step=1, label="高門檻")
                    with gr.Row():
                        btn = gr.Button("生成此風格", variant="primary")
                        btn_all = gr.Button("一次生成全部風格")
                with gr.Column():
                    out = gr.Image(label="生成結果", type="pil")
                    ctrl_preview = gr.Image(label="控制圖預覽（餵給模型的結構）", type="pil")
                    gallery = gr.Gallery(label="全部風格", columns=3, height="auto")

            btn.click(
                generate,
                [inp, model, control, style, steps, ctrl_w, guidance, seed, canny_low, canny_high],
                [out, ctrl_preview],
            )
            btn_all.click(
                generate_all,
                [inp, model, control, steps, ctrl_w, guidance, seed, canny_low, canny_high],
                gallery,
            )

        # ===== 分頁二：局部修改 Inpaint =====
        with gr.Tab("局部修改 Inpaint"):
            gr.Markdown("用筆刷把要修改的區域塗起來，輸入「要換成什麼」，只重畫那塊、其餘保留。")
            with gr.Row():
                with gr.Column():
                    editor = gr.ImageEditor(
                        type="pil",
                        sources=["upload", "webcam"],
                        label="圈選要修改的區域（用筆刷塗）",
                        brush=gr.Brush(colors=["#ff0000"], default_size=30),
                    )
                    region_prompt = gr.Textbox(
                        label="要換成什麼（英文較準）",
                        placeholder="例如：a large wooden bookshelf with books",
                    )
                    model_i = gr.Dropdown(list(MODELS.keys()), value=list(MODELS.keys())[0],
                                          label="底模")
                    control_i = gr.Dropdown(list(INPAINT_CONTROLS.keys()),
                                            value=list(INPAINT_CONTROLS.keys())[0],
                                            label="控制方式（預設：局部重建最會長新東西）")
                    steps_i = gr.Slider(10, 50, value=25, step=1, label="生成步數")
                    ctrl_w_i = gr.Slider(0.0, 2.0, value=1.0, step=0.05, label="控制強度")
                    guidance_i = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="提示遵循度 CFG")
                    strength_i = gr.Slider(0.3, 1.0, value=1.0, step=0.05,
                                           label="改變強度（越高換得越徹底，越低越貼近原本）")
                    seed_i = gr.Number(value=42, label="隨機種子", precision=0)
                    with gr.Accordion("Canny 邊緣參數（只在選 Canny 時生效）", open=False):
                        canny_low_i = gr.Slider(0, 255, value=100, step=1, label="低門檻")
                        canny_high_i = gr.Slider(0, 255, value=200, step=1, label="高門檻")
                    btn_i = gr.Button("局部生成", variant="primary")
                with gr.Column():
                    out_i = gr.Image(label="生成結果", type="pil")
                    mask_preview = gr.Image(label="遮罩預覽（白=會被重畫）", type="pil")

            btn_i.click(
                inpaint,
                [editor, region_prompt, model_i, control_i, steps_i, ctrl_w_i,
                 guidance_i, strength_i, seed_i, canny_low_i, canny_high_i],
                [out_i, mask_preview],
            )

if __name__ == "__main__":
    # server_name="0.0.0.0" 是關鍵：讓同網段的 Xavier 連得進來
    demo.launch(server_name="0.0.0.0", server_port=7860)
