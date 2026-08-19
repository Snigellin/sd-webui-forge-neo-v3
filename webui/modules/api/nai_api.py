"""NovelAI 兼容 API（转发到本地 NovelAI2api 网关）

WebUI 以 --api 模式运行时，暴露 NovelAI 风格端点，把请求转发到随 WebUI 启动的
NovelAI2api 网关（默认 http://127.0.0.1:18787），由网关调用 NovelAI 官方 API。

端点:
  POST /ai/generate-image       NovelAI 格式（input + parameters）-> 网关 /api/image/generate
  POST /v1/images/generations   OpenAI 图像格式 -> 网关 /v1/images/generations（b64_json）
  GET  /v1/models               OpenAI 模型列表 -> 网关 /v1/models

配置（Settings -> Forge Hidden Options，或直接编辑 webui/config.json）:
  forge_api_keys_map[novelai]  NovelAI Persistent API Token（pst-...，前端 API Key 框按供应商保存）
  novelai_gateway_url   本地网关地址，默认 http://127.0.0.1:18787
"""
import requests
from fastapi import HTTPException

import modules.shared as shared

DEFAULT_GATEWAY_URL = "http://127.0.0.1:18787"
DEFAULT_MODEL = "nai-diffusion-4-5-full"

# NovelAI 默认负面提示词（uc）。v4/v4.5 模型要求 v4_negative_prompt 结构，
# negative 为空会导致网关/上游返回空图，故缺省时用官方默认 uc 填充。
NAI_DEFAULT_UC = "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, artist name"


def _gateway_url() -> str:
    return (getattr(shared.opts, "novelai_gateway_url", "") or DEFAULT_GATEWAY_URL).rstrip("/")


def _api_key() -> str:
    # 优先取 per-provider map 里 novelai 的 key，其次当前 forge_api_key
    keys_map = getattr(shared.opts, "forge_api_keys_map", None) or {}
    return (keys_map.get("novelai", "") or getattr(shared.opts, "forge_api_key", "") or "").strip()


def _headers() -> dict:
    key = _api_key()
    if not key:
        raise HTTPException(
            status_code=400,
            detail="未配置 NovelAI API Key（请切换到 novelai 供应商后在 WebUI 的 API Key 输入框中填写）",
        )
    return {"Authorization": f"Bearer {key}"}


def _forward(method: str, path: str, *, json=None, timeout: int = 300) -> dict:
    url = f"{_gateway_url()}{path}"
    try:
        resp = requests.request(method, url, headers=_headers(), json=json, timeout=timeout)
    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=502,
            detail=f"NovelAI2api 网关不可达: {_gateway_url()}（请确认网关已随 WebUI 启动）",
        )
    except requests.exceptions.Timeout:
        raise HTTPException(status_code=504, detail="NovelAI2api 网关请求超时")
    if resp.status_code >= 400:
        try:
            detail = resp.json()
        except Exception:
            detail = resp.text[:300]
        raise HTTPException(status_code=502, detail=f"网关错误 {resp.status_code}: {detail}")
    return resp.json()


class NaiApi:
    """NovelAI 兼容端点：转发到本地 NovelAI2api 网关。"""

    def __init__(self, api, queue_lock=None):
        self.api = api
        api.add_api_route("/ai/generate-image", self.generate_image, methods=["POST"])
        api.add_api_route("/v1/images/generations", self.openai_images, methods=["POST"])
        api.add_api_route("/v1/models", self.models, methods=["GET"])

    def generate_image(self, request: dict):
        """NovelAI 格式 txt2img：{input, model, parameters:{width,height,scale,sampler,steps,n_samples,seed,uc,...}}"""
        parameters = request.get("parameters") or {}
        model = request.get("model") or parameters.get("model") or DEFAULT_MODEL
        prompt = str(request.get("input") or request.get("prompt") or parameters.get("input") or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="缺少 input 提示词")

        seed = int(parameters.get("seed", 0) or 0)
        if seed < 0:
            seed = 0  # 上游 seed 为 uint64，负数非法；NovelAI 约定 0 = 随机

        neg = str(parameters.get("uc") or parameters.get("negative_prompt") or "").strip() or NAI_DEFAULT_UC
        payload = {
            "prompt": prompt,
            "negative_prompt": neg,
            "model": model,
            "action": str(request.get("action") or "generate"),
            "width": int(parameters.get("width", 1024) or 1024),
            "height": int(parameters.get("height", 1024) or 1024),
            "steps": int(parameters.get("steps", 28) or 28),
            "scale": int(parameters.get("scale", 5) or 5),
            "sampler": parameters.get("sampler") or "k_euler_ancestral",
            "n_samples": max(1, int(parameters.get("n_samples", 1) or 1)),
            "seed": seed,
        }

        result = _forward("POST", "/api/image/generate", json=payload)
        data = result.get("data", {})
        images = [img["base64"] for img in data.get("images", []) if img.get("base64")]
        return {"status": "success", "data": images}

    def openai_images(self, request: dict):
        """OpenAI 图像格式 -> 网关原生 /api/image/generate（该路径已实测可用）-> 包装回 OpenAI 格式"""
        import time as _time

        prompt = str(request.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="缺少 prompt")

        size = str(request.get("size") or "1024x1024")
        width, height = 1024, 1024
        if "x" in size:
            try:
                w, h = size.lower().split("x")
                width, height = int(w), int(h)
            except Exception:
                pass

        neg = str(request.get("negative_prompt") or "").strip() or NAI_DEFAULT_UC
        payload = {
            "prompt": prompt,
            "negative_prompt": neg,
            "model": request.get("model") or DEFAULT_MODEL,
            "action": "generate",
            "width": width,
            "height": height,
            "steps": int(request.get("steps", 28) or 28),
            "scale": int(request.get("scale", 5) or 5),
            "sampler": request.get("sampler") or "k_euler_ancestral",
            "n_samples": max(1, int(request.get("n") or 1)),
            "seed": max(0, int(request.get("seed", 0) or 0)),
        }
        result = _forward("POST", "/api/image/generate", json=payload)
        data = result.get("data", {})
        images = [img["base64"] for img in data.get("images", []) if img.get("base64")]
        return {"created": int(_time.time()), "data": [{"b64_json": b} for b in images]}

    def models(self):
        result = _forward("GET", "/v1/models", timeout=30)
        return result
