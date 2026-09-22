import json
import logging
import os
import ssl
import time
from io import BytesIO
from enum import Enum

import requests
from PIL import Image
from requests.adapters import HTTPAdapter

logger = logging.getLogger("api_providers")

# Create a custom SSLContext that ignores unexpected EOF errors
_ssl_context = ssl.create_default_context()
_ssl_context.check_hostname = False
_ssl_context.verify_mode = ssl.CERT_NONE
try:
    _ssl_context.options |= ssl.OP_IGNORE_UNEXPECTED_EOF
except AttributeError:
    pass


class _SSLAdapter(HTTPAdapter):
    """HTTPAdapter that uses the custom SSL context."""
    def init_poolmanager(self, *args, **kwargs):
        kwargs["ssl_context"] = _ssl_context
        return super().init_poolmanager(*args, **kwargs)

    def send(self, *args, **kwargs):
        kwargs["verify"] = False
        return super().send(*args, **kwargs)


def _make_session() -> requests.Session:
    """Create a requests Session that bypasses proxy and uses custom SSL context."""
    sess = requests.Session()
    sess.trust_env = False
    sess.mount("https://", _SSLAdapter())
    sess.mount("http://", _SSLAdapter())
    return sess

# In-memory session API key (not persisted to disk)
_session_api_key = ""


def set_session_api_key(key: str) -> None:
    """Store the API key in memory for the current session."""
    global _session_api_key
    _session_api_key = key


def get_session_api_key() -> str:
    """Get the current session's API key from memory."""
    return _session_api_key


# In-memory reference images (from image_stitch plugin, for API editing models)
_reference_images: list[Image.Image] = []


def set_reference_images(images: list[Image.Image]) -> None:
    """Store reference images for API image editing models."""
    global _reference_images
    _reference_images = images


def get_reference_images() -> list[Image.Image]:
    """Get the current reference images."""
    return _reference_images


def clear_reference_images() -> None:
    """Clear reference images."""
    global _reference_images
    _reference_images = []


_last_generated_image = None
_mmw_base_image = None


def set_last_generated_image(image: Image.Image) -> None:
    global _last_generated_image
    _last_generated_image = image


def get_last_generated_image():
    return _last_generated_image


def set_mmw_base_image(image: Image.Image) -> None:
    global _mmw_base_image
    _mmw_base_image = image


def get_mmw_base_image():
    return _mmw_base_image


def _pil_to_data_url(img: Image.Image) -> str:
    """Convert a PIL Image to a compressed base64 data URL."""
    import base64
    from io import BytesIO

    # Resize to max 1024px on longest side to reduce payload size
    max_size = 1024
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / max(w, h)
        img = img.resize((int(w * ratio), int(h * ratio)), Image.Resampling.LANCZOS)

    # Use JPEG with quality 80 for smaller payload
    buf = BytesIO()
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    img.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


class ApiProvider(Enum):
    modelscope = 1
    dashscope = 2
    pixapi = 3
    openai = 4
    novelai = 5
    zhipu = 7
    doubao = 8
    gemini = 9
    baidu = 10
    hunyuan = 11
    spark = 12
    siliconflow = 13
    nvidia_nim = 14
    stability = 15
    minimax = 16
    ideogram = 17
    mmw = 18
    custom = 6

    @staticmethod
    def choices() -> list[str]:
        # 自定义提供商固定排在所有供应商最下面
        names = [p.name for p in ApiProvider]
        return [n for n in names if n != "custom"] + (["custom"] if "custom" in names else [])

    @staticmethod
    def display_name(name: str) -> str:
        names = {
            "modelscope": "ModelScope API",
            "dashscope": "DashScope (Qwen-Image)",
            "pixapi": "Pixapi.ai",
            "openai": "OpenAI (GPT-Image)",
            "novelai": "NovelAI",
            "zhipu": "智谱 (BigModel)",
            "doubao": "豆包 (火山方舟 Seedream)",
            "gemini": "Gemini",
            "baidu": "百度千帆 (文心/qwen-image)",
            "hunyuan": "腾讯混元",
            "spark": "讯飞星火",
            "siliconflow": "硅基流动 (SiliconFlow)",
            "nvidia_nim": "NVIDIA NIM",
            "stability": "Stability AI",
            "minimax": "MiniMax",
            "ideogram": "Ideogram",
            "mmw": "api.mmw.ink/nai",
            "custom": "自定义提供商",
        }
        return names.get(name, name)


API_PROVIDER_CONFIGS = {
    "modelscope": {
        "api_root": "https://api-inference.modelscope.cn",
        "base_url": "https://api-inference.modelscope.cn/v1/images/generations",
        "doc_url": "https://www.modelscope.cn/docs/API-Inference/Overview",
        "fallback_models": [
            "Qwen/Qwen-Image-2512",
            "Qwen/Qwen-Image-Edit-2511",
            "FireRedTeam/FireRed-Image-Edit-1.1",
            "krea/Krea-2-Turbo",
        ],
    },
    "dashscope": {
        "api_root": "https://dashscope.aliyuncs.com",
        "base_url": "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
        "doc_url": "https://help.aliyun.com/zh/model-studio/qwen-image-generation-and-editing-api-reference",
        "fallback_models": [
            "qwen-image-3.0",
            "qwen-image-3.0-pro",
        ],
    },
    "pixapi": {
        "api_root": "https://api.pixapi.ai",
        "base_url": "https://api.pixapi.ai/v1/images/generations",
        "doc_url": "https://pixapi.ai/docs",
        "fallback_models": [
            "gpt-image-2",
            "nano-banana",
            "gemini-3-pro-image-preview",
            "gemini-3.1-flash-lite-image",
            "gemini-3.1-flash-image-preview",
        ],
    },
    "openai": {
        "api_root": "https://api.openai.com",
        "base_url": "https://api.openai.com/v1/images/generations",
        "doc_url": "https://platform.openai.com/docs/api-reference/images",
        "fallback_models": [
            "gpt-image-2",
            "dall-e-3",
            "dall-e-2",
        ],
    },
    "novelai": {
        "api_root": "https://image.novelai.net",
        "base_url": "https://image.novelai.net/ai/generate-image",
        "doc_url": "https://docs.novelai.net/image/generate.html",
        # 写死可用模型列表（已实测可用）：动态获取/探测混入失效模型，暂时停用。
        # 如官方发布新模型，在此追加模型名即可（或启用下方 fetch_novelai_models 动态获取）。
        "fallback_models": [
            "nai-diffusion-5-full",
            "nai-diffusion-5-curated",
            "nai-diffusion-4-5-full",
            "nai-diffusion-4-5-curated",
            "nai-diffusion-4-full",
            "nai-diffusion-4-curated",
            "nai-diffusion-3",
            "nai-diffusion-3-furry",
        ],
    },
    "mmw": {
        "api_root": "https://api.mmw.ink/nai",
        "base_url": "https://api.mmw.ink/nai/v1/images/generations",
        "doc_url": "https://studio.mmw.ink/novelai-byok/",
        "fallback_models": [
            "nai-diffusion-5-full",
            "nai-diffusion-5-curated",
            "nai-diffusion-4-5-full",
            "nai-diffusion-4-5-curated",
            "nai-diffusion-4-full",
            "nai-diffusion-4-curated-preview",
            "nai-diffusion-3",
            "nai-diffusion-furry-3",
        ],
    },
    "custom": {
        "api_root": "",
        "base_url": "",
        "doc_url": "",
        "fallback_models": [],
    },
    "zhipu": {
        "api_root": "https://open.bigmodel.cn/api/paas/v4",
        "base_url": "https://open.bigmodel.cn/api/paas/v4/images/generations",
        "doc_url": "https://docs.bigmodel.cn/cn/guide/develop/image/cogview",
        "fallback_models": [
            "cogview-4-250304",
            "cogview-4",
            "cogview-3-flash",
        ],
    },
    "doubao": {
        "api_root": "https://ark.cn-beijing.volces.com/api/v3",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3/images/generations",
        "doc_url": "https://www.volcengine.com/docs/82379",
        "fallback_models": [
            "doubao-seedream-3-0-t2i",
        ],
    },
    "gemini": {
        "api_root": "https://generativelanguage.googleapis.com/v1beta",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/models",
        "doc_url": "https://ai.google.dev/gemini-api/docs/image-generation",
        "fallback_models": [
            "gemini-2.0-flash-preview-image-generation",
            "gemini-2.5-flash-image",
        ],
    },
    "baidu": {
        "api_root": "https://qianfan.baidubce.com/v2",
        "base_url": "https://qianfan.baidubce.com/v2/images/generations",
        "doc_url": "https://cloud.baidu.com/doc/qianfan-api/s/8m7u6un8a",
        "fallback_models": [
            "qwen-image",
            "ernie-image",
            "flux.1-schnell",
        ],
    },
    "hunyuan": {
        "api_root": "https://api.hunyuan.cloud.tencent.com/v1",
        "base_url": "https://api.hunyuan.cloud.tencent.com/v1/images/generations",
        "doc_url": "https://cloud.tencent.com/document/product/1668",
        "fallback_models": [
            "hunyuan-image",
            "hunyuan-image-3",
        ],
    },
    "spark": {
        "api_root": "https://spark-api-open.xf-yun.com/v1",
        "base_url": "https://spark-api-open.xf-yun.com/v1/images/generations",
        "doc_url": "https://www.xfyun.cn/doc/spark/ImageGeneration.html",
        "fallback_models": [
            "spark-image",
        ],
    },
    "siliconflow": {
        "api_root": "https://api.siliconflow.cn/v1",
        "base_url": "https://api.siliconflow.cn/v1/images/generations",
        "doc_url": "https://docs.siliconflow.cn/cn/api-reference/images/images-generations",
        "fallback_models": [
            "Qwen/Qwen-Image",
            "black-forest-labs/FLUX.1-schnell",
            "Kwai-Kolors/Kolors",
        ],
    },
    "nvidia_nim": {
        "api_root": "https://integrate.api.nvidia.com/v1",
        "base_url": "https://integrate.api.nvidia.com/v1/images/generations",
        "doc_url": "https://build.nvidia.com",
        "fallback_models": [
            "stabilityai/sdxl-turbo",
            "black-forest-labs/flux.1-schnell",
        ],
    },
    "stability": {
        "api_root": "https://api.stability.ai/v2beta",
        "base_url": "https://api.stability.ai/v2beta/stable-image/generate/ultra",
        "doc_url": "https://platform.stability.ai/docs/api-reference",
        "fallback_models": [
            "ultra",
            "core",
            "sd3-large",
        ],
    },
    "minimax": {
        "api_root": "https://api.minimax.chat/v1",
        "base_url": "https://api.minimax.chat/v1/image_generation",
        "doc_url": "https://platform.minimaxi.com/document/Image",
        "fallback_models": [
            "image-01",
        ],
    },
    "ideogram": {
        "api_root": "https://api.ideogram.ai",
        "base_url": "https://api.ideogram.ai/generate",
        "doc_url": "https://developer.ideogram.ai/api-reference/operation/create-generations",
        "fallback_models": [
            "V_2",
            "V_2_TURBO",
        ],
    },
}

# 各提供商模型列表的动态获取配置（刷新模型时使用，模型列表不再写死）：
#   models_path     - 覆盖默认的 /v1/models 端点路径
#   models_auth     - bearer(默认) | jwt(智谱签名) | header(Gemini X-Goog-Api-Key)
#   model_keywords  - 关键词过滤；空列表表示不过滤（该端点只返回图像模型）
MODELS_FETCH_CONFIG = {
    "dashscope": {"models_path": "/compatible-mode/v1/models"},
    "zhipu": {"models_path": "/api/paas/v4/models", "models_auth": "jwt", "model_keywords": ["cogview", "image"]},
    "doubao": {"models_path": "/api/v3/models", "model_keywords": ["seedream", "image"]},
    "gemini": {"models_path": "/v1beta/models", "models_auth": "header", "model_keywords": ["image"]},
    "baidu": {"models_path": "/v2/models", "model_keywords": ["qwen-image", "ernie-image", "ernie", "flux", "image"]},
    "hunyuan": {"model_keywords": ["hunyuan-image"]},
    "spark": {"model_keywords": ["spark-image", "image", "text2image"]},
    "siliconflow": {"model_keywords": ["image", "flux", "kolors", "sdxl", "stable-diffusion", "sd3", "aura", "playground", "nano-banana", "krea", "seedream", "qwen-image"]},
    "nvidia_nim": {"model_keywords": ["image", "flux", "sdxl", "stable-diffusion", "sd3", "nano-banana", "qwen-image", "veo", "canvas"]},
    "stability": {"models_path": "/v1/engines/list", "model_keywords": ["ultra", "core", "sd3"]},
    "minimax": {"model_keywords": ["image"]},
    "ideogram": {"model_keywords": []},
    "mmw": {"models_path": "/v1/models", "model_keywords": []},
}

# 默认关键词过滤（modelscope / dashscope / pixapi / openai / custom 等）
DEFAULT_IMAGE_KEYWORDS = (
    "image", "img", "dall-e", "flux", "stable-diffusion", "sdxl", "sd3",
    "kandinsky", "ideogram", "pix", "krea", "kolors", "seedream", "cogview",
    "hunyuan-image", "ernie-image", "qwen-image", "gemini", "aura", "playground",
    "veo", "nano-banana", "spark-image",
)


def _novelai_gateway_url() -> str:
    """解析 NovelAI2api 本地网关地址：优先环境变量，其次设置项，默认 127.0.0.1:18787。"""
    import modules.shared as shared

    url = (os.environ.get("NOVELAI_GATEWAY_URL") or "").strip()
    if not url:
        url = (getattr(shared.opts, "novelai_gateway_url", "") or "").strip()
    return (url or "http://127.0.0.1:18787").rstrip("/")


def fetch_novelai_models(api_key: str) -> tuple[list[str], bool]:
    """【已停用】从本地 NovelAI2api 网关的 /api/models 拉取图像模型目录（动态，含最新模型如 V5）。

    动态获取混入失效模型（如 inpainting 变体在 generate 下不可用），暂时注释停用；
    NovelAI 走写死的可用模型列表（API_PROVIDER_CONFIGS["novelai"]["fallback_models"]）。
    如需恢复：取消本函数与 fetch_models_from_api 中 novelai 分支的注释即可。
    """
    # gateway = _novelai_gateway_url()
    # config = API_PROVIDER_CONFIGS.get("novelai") or {}
    # fallback = config.get("fallback_models", [])
    # try:
    #     sess = _make_session()
    #     resp = sess.get(
    #         f"{gateway}/api/models",
    #         headers={"Authorization": f"Bearer {api_key}"},
    #         timeout=15,
    #     )
    #     if resp.status_code >= 400:
    #         logger.warning(f"NovelAI 网关 /api/models 返回 {resp.status_code}: {resp.text[:200]}")
    #         return fallback, False
    #     result = resp.json()
    #     data = result.get("data") or {}
    #     image_models = [m.get("name") for m in (data.get("image") or []) if m.get("name")]
    #     if not image_models:
    #         logger.warning("NovelAI 网关未返回图像模型，使用预设列表")
    #         return fallback, False
    #     logger.info(f"从 NovelAI 网关获取 {len(image_models)} 个图像模型")
    #     return sorted(image_models), True
    # except Exception as e:
    #     logger.warning(f"从 NovelAI 网关获取模型失败: {e}，使用预设列表")
    #     return fallback, False
    config = API_PROVIDER_CONFIGS.get("novelai") or {}
    fallback = config.get("fallback_models", [])
    return fallback, False


def fetch_models_from_api(provider: str, api_key: str) -> tuple[list[str], bool]:
    """动态获取提供商可用模型列表（不写死）；获取失败或识别不到图像模型时回退到预设列表。

    Returns (models, from_api) where from_api=True if list came from API, False if fallback.
    """
    config = API_PROVIDER_CONFIGS.get(provider)
    if not config:
        return [], False

    # NovelAI：动态获取【已停用】（动态列表混入失效模型），直接返回写死的可用模型列表。
    # 如需恢复动态获取：取消下面的注释，并启用 fetch_novelai_models 内代码。
    # if provider == "novelai":
    #     return fetch_novelai_models(api_key)
    if provider == "novelai":
        fallback = config.get("fallback_models", [])
        return fallback, False

    api_root = config.get("api_root", "")
    if provider == "custom":
        # 自定义提供商：接口地址来自设置
        import modules.shared as shared
        api_root = (getattr(shared.opts, "forge_api_custom_base_url", "") or "").rstrip("/")
    if not api_root or not api_key:
        return [], False

    fetch_cfg = MODELS_FETCH_CONFIG.get(provider, {})
    url = f"{api_root}{fetch_cfg.get('models_path', '/v1/models')}"
    auth = fetch_cfg.get("models_auth", "bearer")
    keywords = fetch_cfg.get("model_keywords", DEFAULT_IMAGE_KEYWORDS)

    headers = {"Content-Type": "application/json"}
    if auth == "jwt":
        headers["Authorization"] = f"Bearer {_zhipu_token(api_key)}"
    elif auth == "header":
        headers["X-Goog-Api-Key"] = api_key
    else:
        headers["Authorization"] = f"Bearer {api_key}"

    logger.info(f"Fetching models from {url}")
    try:
        sess = _make_session()
        resp = sess.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        result = resp.json()
        logger.debug(f"Raw {provider} models response: {json.dumps(result, ensure_ascii=False)[:1000]}")
    except Exception as e:
        logger.warning(f"Failed to fetch models from {provider} API: {e}")
        return config.get("fallback_models", []), False

    image_models = extract_image_models(provider, result, keywords)
    if not image_models:
        logger.warning(f"{provider}: 未从 API 识别出图像模型，使用预设列表")
        return config.get("fallback_models", []), False

    logger.info(f"Fetched {len(image_models)} image models from {provider} API")
    return sorted(image_models), True


def extract_image_models(provider: str, result: dict, keywords) -> list[str]:
    """从模型列表响应中提取图像生成模型 ID（按提供商适配解析与过滤）。"""
    ids: list[str] = []

    # Gemini: {"models": [{"name": "models/gemini-2.5-flash-image", "supportedGenerationMethods": [...]}]}
    if provider == "gemini" and isinstance(result.get("models"), list):
        for item in result["models"]:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).removeprefix("models/")
            if not name:
                continue
            methods = item.get("supportedGenerationMethods") or []
            if "generateImages" in methods or "image" in name.lower():
                ids.append(name)
        return ids

    # Stability legacy engines: {"data": [{"id": "...", "type": "STABLE_DIFFUSION"}]}
    if provider == "stability":
        data = result.get("data")
        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and item.get("id"):
                    ids.append(str(item["id"]))
        return ids

    # OpenAI 兼容: {"data": [{"id": "...", "category": "image"}]}
    raw_ids: list[str] = []
    category_map: dict[str, str] = {}
    if isinstance(result.get("data"), list):
        for item in result["data"]:
            if isinstance(item, dict) and item.get("id"):
                mid = str(item["id"])
                raw_ids.append(mid)
                category_map[mid] = str(item.get("category", "") or "")

    if raw_ids and any(v.lower() == "image" for v in category_map.values()):
        # 有 image 分类字段时按分类过滤
        return [mid for mid in raw_ids if category_map.get(mid, "").lower() == "image"]

    if not raw_ids:
        return []

    if not keywords:
        return raw_ids  # 空关键词 = 不过滤（如 Ideogram 只返回图像模型）

    kept = [mid for mid in raw_ids if any(kw.lower() in mid.lower() for kw in keywords)]
    return kept


def call_api_modelscope(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    config = API_PROVIDER_CONFIGS["modelscope"]
    base_url = config["api_root"]

    common_headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "prompt": prompt,
        "n": n_iter * batch_size,
        "size": f"{width}x{height}",
    }

    if negative_prompt:
        payload["negative_prompt"] = negative_prompt

    # Add reference images for editing models (e.g. Qwen-Image-Edit-2511)
    is_edit_model = "edit" in model.lower()
    logger.info(f"ModelScope: model={model}, is_edit={is_edit_model}, has_ref={bool(reference_images)}, ref_count={len(reference_images) if reference_images else 0}")
    if is_edit_model:
        if not reference_images:
            raise RuntimeError(f"编辑模型 {model} 需要上传参考图片，请先在多图参考插件中上传参考图片")
        image_urls = [_pil_to_data_url(img) for img in reference_images]
        payload["image_url"] = image_urls
        logger.info(f"Added {len(reference_images)} reference image(s) to ModelScope edit model payload")

    # Use a session that ignores proxy env vars and uses custom SSL context
    session = _make_session()

    # Step 1: Submit task with async mode
    submit_url = f"{base_url}/v1/images/generations"
    async_headers = {**common_headers, "X-ModelScope-Async-Mode": "true"}

    logger.info(f"Submitting ModelScope async task: {submit_url}")
    logger.info(f"Payload: {json.dumps(payload, ensure_ascii=False)[:500]}")

    try:
        resp = session.post(
            submit_url,
            headers=async_headers,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=120,
        )
        resp.raise_for_status()
        result = resp.json()
    except requests.exceptions.HTTPError as e:
        error_body = e.response.text if e.response is not None else str(e)
        status_code = e.response.status_code if e.response is not None else "unknown"
        logger.error(f"ModelScope HTTP error {status_code}: {error_body}")
        raise RuntimeError(f"ModelScope API error {status_code}: {error_body}")
    except requests.exceptions.ConnectionError as e:
        logger.error(f"ModelScope connection error: {e}")
        raise RuntimeError(f"ModelScope connection error: {e}")
    except requests.exceptions.Timeout as e:
        logger.error(f"ModelScope timeout: {e}")
        raise RuntimeError(f"ModelScope timeout: {e}")

    logger.debug(f"Submit response: {json.dumps(result, ensure_ascii=False)[:500]}")

    task_id = result.get("task_id")
    if not task_id:
        raise RuntimeError(f"ModelScope API did not return task_id. Response: {result}")

    logger.info(f"Task submitted, task_id: {task_id}")

    # Step 2: Poll task status
    # NOTE: Always use "image_generation" as the task type for polling,
    # even for edit models. The official ModelScope SDK/examples confirm
    # that the polling endpoint only recognizes "image_generation".
    task_headers = {**common_headers, "X-ModelScope-Task-Type": "image_generation"}
    logger.info(f"Polling task {task_id} with task type: image_generation")
    poll_url = f"{base_url}/v1/tasks/{task_id}"

    max_retries = 120
    retry_count = 0

    while retry_count < max_retries:
        time.sleep(5)
        retry_count += 1

        try:
            resp = session.get(poll_url, headers=task_headers, timeout=60)
            resp.raise_for_status()
            result = resp.json()
        except requests.exceptions.HTTPError as e:
            error_body = e.response.text if e.response is not None else str(e)
            status_code = e.response.status_code if e.response is not None else "unknown"
            logger.error(f"Poll HTTP error {status_code}: {error_body}")
            raise RuntimeError(f"ModelScope poll error {status_code}: {error_body}")
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
            # Retry on transient connection/timeout errors
            if retry_count < 3:
                logger.warning(f"Poll connection error (attempt {retry_count}), retrying: {e}")
                continue
            logger.error(f"Poll connection error: {e}")
            raise RuntimeError(f"ModelScope poll connection error: {e}")

        logger.debug(f"Poll response ({retry_count}): {json.dumps(result, ensure_ascii=False)[:300]}")

        task_status = result.get("task_status", "")

        if task_status == "SUCCEED":
            logger.info(f"Task {task_id} completed successfully")
            images = []
            output_images = result.get("output_images", [])
            if not output_images:
                output_images = result.get("images", [])
            for img_url in output_images:
                images.append(_download_image(img_url))
            return images

        elif task_status == "FAILED":
            error_msg = result.get("message", "Unknown error")
            logger.error(f"Task {task_id} failed: {error_msg}")
            raise RuntimeError(f"ModelScope image generation failed: {error_msg}")

        logger.info(f"Task {task_id} status: {task_status}, retrying in 5s...")

    raise RuntimeError(f"ModelScope task {task_id} timed out after {max_retries * 5} seconds")


def call_api_dashscope(prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int) -> list[Image.Image]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"text": prompt}
                    ],
                }
            ],
        },
        "parameters": {
            "size": f"{width}x{height}",
            "n": n_iter * batch_size,
        },
    }

    config = API_PROVIDER_CONFIGS["dashscope"]
    return _call_dashscope_api(config["base_url"], headers, payload, n_iter * batch_size)


def _call_dashscope_api(url: str, headers: dict, payload: dict, expected_count: int) -> list[Image.Image]:
    logger.info(f"Calling DashScope API: {url}")
    logger.info(f"Payload: {json.dumps(payload, ensure_ascii=False)[:500]}")

    sess = _make_session()

    try:
        resp = sess.post(
            url,
            headers=headers,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=120,
        )
        resp.raise_for_status()
        result = resp.json()
    except requests.exceptions.HTTPError as e:
        error_body = e.response.text if e.response is not None else str(e)
        status_code = e.response.status_code if e.response is not None else "unknown"
        logger.error(f"DashScope HTTP error {status_code}: {error_body}")
        raise RuntimeError(f"DashScope API error {status_code}: {error_body}")
    except requests.exceptions.ConnectionError as e:
        logger.error(f"DashScope connection error: {e}")
        raise RuntimeError(f"DashScope API connection error: {e}")
    except requests.exceptions.Timeout as e:
        logger.error(f"DashScope timeout: {e}")
        raise RuntimeError(f"DashScope API timeout: {e}")

    logger.debug(f"DashScope response: {json.dumps(result, ensure_ascii=False)[:500]}")

    images = []
    # DashScope response format: { "output": { "choices": [ { "message": { "content": [ { "image": "base64" } ] } } ] } }
    output = result.get("output", {})
    choices = output.get("choices", [])
    for choice in choices:
        message = choice.get("message", {})
        content = message.get("content", [])
        for item in content:
            if "image" in item:
                img_data = item["image"]
                # Check if it's a base64 string or a URL
                if img_data.startswith("http"):
                    images.append(_download_image(img_data))
                else:
                    import base64
                    images.append(Image.open(BytesIO(base64.b64decode(img_data))))

    return images


def _download_image(url: str) -> Image.Image:
    sess = _make_session()
    resp = sess.get(url, timeout=60)
    resp.raise_for_status()
    return Image.open(BytesIO(resp.content))


def _call_openai_images_api(url: str, headers: dict, payload: dict, expected_count: int) -> list[Image.Image]:
    """Call an OpenAI-compatible /v1/images/generations endpoint."""
    logger.info(f"Calling OpenAI-compatible API: {url}")
    logger.info(f"Payload: {json.dumps(payload, ensure_ascii=False)[:500]}")

    sess = _make_session()

    try:
        resp = sess.post(
            url,
            headers=headers,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=120,
        )
        resp.raise_for_status()
        result = resp.json()
    except requests.exceptions.HTTPError as e:
        error_body = e.response.text if e.response is not None else str(e)
        status_code = e.response.status_code if e.response is not None else "unknown"
        logger.error(f"OpenAI API HTTP error {status_code}: {error_body}")
        raise RuntimeError(f"API error {status_code}: {error_body}")
    except requests.exceptions.ConnectionError as e:
        logger.error(f"OpenAI API connection error: {e}")
        raise RuntimeError(f"API connection error: {e}")
    except requests.exceptions.Timeout as e:
        logger.error(f"OpenAI API timeout: {e}")
        raise RuntimeError(f"API timeout: {e}")

    logger.debug(f"OpenAI API response: {json.dumps(result, ensure_ascii=False)[:500]}")

    images = []
    # Standard OpenAI response: { "data": [ { "b64_json": "..." } ] } or { "data": [ { "url": "..." } ] }
    data_list = result.get("data", [])
    for item in data_list:
        if "b64_json" in item:
            import base64
            img_data = base64.b64decode(item["b64_json"])
            images.append(Image.open(BytesIO(img_data)))
        elif "url" in item:
            images.append(_download_image(item["url"]))

    return images


def _pixels_to_aspect_ratio(width: int, height: int) -> str:
    """Convert pixel dimensions to the closest supported aspect ratio string."""
    supported_ratios = [
        "1:1", "16:9", "9:16", "4:3", "3:4", "2:3", "3:2",
        "4:5", "5:4", "21:9", "1:4", "4:1", "8:1", "1:8",
    ]
    target = width / height
    closest = min(supported_ratios, key=lambda r: abs(target - (int(r.split(":")[0]) / int(r.split(":")[1]))))
    return closest


def call_api_pixapi(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    config = API_PROVIDER_CONFIGS["pixapi"]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "prompt": prompt,
        "n": n_iter * batch_size,
        "size": _pixels_to_aspect_ratio(width, height),
    }

    if negative_prompt:
        payload["negative_prompt"] = negative_prompt

    if reference_images:
        image_urls = [_pil_to_data_url(img) for img in reference_images]
        payload["image_url"] = image_urls
        logger.info(f"Added {len(reference_images)} reference image(s) to Pixapi payload")

    return _call_openai_images_api(config["base_url"], headers, payload, n_iter * batch_size)


def call_api_openai(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    config = API_PROVIDER_CONFIGS["openai"]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": model,
        "prompt": prompt,
        "n": n_iter * batch_size,
        "size": f"{width}x{height}",
    }

    if negative_prompt:
        payload["negative_prompt"] = negative_prompt

    if reference_images:
        image_urls = [_pil_to_data_url(img) for img in reference_images]
        payload["image_url"] = image_urls
        logger.info(f"Added {len(reference_images)} reference image(s) to OpenAI payload")

    return _call_openai_images_api(config["base_url"], headers, payload, n_iter * batch_size)


NAI_DEFAULT_UC = "lowres, bad anatomy, bad hands, text, error, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality, normal quality, jpeg artifacts, signature, watermark, username, blurry, artist name"


def call_api_novelai(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """通过本地 NovelAI2api 网关调用 NovelAI 生成图片。

    适配 NovelAI 私有行为:
      - seed 在上游参数 schema 中是 uint64，负数非法；0 表示随机
      - negative_prompt 为空时 v4/v4.5 模型不会返回图片，需用官方默认 UC 兜底
    """
    import base64 as _b64

    gateway = _novelai_gateway_url()
    neg = (negative_prompt or "").strip() or NAI_DEFAULT_UC

    payload = {
        "prompt": (prompt or "").strip(),
        "negative_prompt": neg,
        "model": model or "nai-diffusion-5-full",
        "action": "generate",
        "width": width or 1024,
        "height": height or 1024,
        "steps": 28,
        "scale": 5,
        "sampler": "k_euler_ancestral",
        "n_samples": max(1, (n_iter or 1) * (batch_size or 1)),
        "seed": 0,
    }

    session = _make_session()
    try:
        resp = session.post(
            f"{gateway}/api/image/generate",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=300,
        )
    except requests.exceptions.ConnectionError as e:
        logger.error(f"NovelAI gateway connection error: {e}")
        raise RuntimeError(f"NovelAI 网关不可达: {gateway}（请确认 NovelAI2api 已随 WebUI 启动）: {e}")
    except requests.exceptions.Timeout as e:
        logger.error(f"NovelAI gateway timeout: {e}")
        raise RuntimeError(f"NovelAI 网关超时: {e}")

    if resp.status_code >= 400:
        raise RuntimeError(f"NovelAI 网关错误 {resp.status_code}: {resp.text[:500]}")

    try:
        result = resp.json()
    except Exception as e:
        raise RuntimeError(f"NovelAI 网关响应解析失败: {e}")

    images = []
    for img in result.get("data", {}).get("images", []) or []:
        b64 = img.get("base64")
        if b64:
            try:
                images.append(Image.open(BytesIO(_b64.b64decode(b64))))
            except Exception as e:
                logger.warning(f"NovelAI image decode failed: {e}")
    if not images:
        raise RuntimeError("NovelAI 未返回图片（网关返回空图）")
    return images


def call_api_mmw(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    import base64 as _b64

    config = API_PROVIDER_CONFIGS["mmw"]
    url = config["base_url"]
    neg = (negative_prompt or "").strip() or NAI_DEFAULT_UC
    n_samples = max(1, (n_iter or 1) * (batch_size or 1))
    nai = {
        "action": "generate",
        "steps": 28,
        "scale": 5,
        "sampler": "k_euler_ancestral",
        "seed": 0,
        "n_samples": n_samples,
    }
    payload = {
        "prompt": (prompt or "").strip(),
        "negative_prompt": neg,
        "model": model or "nai-diffusion-5-full",
        "size": f"{width or 1024}x{height or 1024}",
        "width": width or 1024,
        "height": height or 1024,
        "response_format": "b64_json",
        "nai": nai,
    }

    session = _make_session()
    try:
        resp = session.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=300,
        )
    except requests.exceptions.ConnectionError as e:
        logger.error(f"mmw connection error: {e}")
        raise RuntimeError(f"api.mmw.ink/nai 不可达: {e}")
    except requests.exceptions.Timeout as e:
        logger.error(f"mmw timeout: {e}")
        raise RuntimeError(f"api.mmw.ink/nai 请求超时: {e}")

    if resp.status_code >= 400:
        raise RuntimeError(f"api.mmw.ink/nai 错误 {resp.status_code}: {resp.text[:500]}")

    try:
        result = resp.json()
    except Exception as e:
        raise RuntimeError(f"api.mmw.ink/nai 响应解析失败: {e}")

    images = []
    for item in result.get("data", []) or []:
        b64 = item.get("b64_json") if isinstance(item, dict) else None
        if b64:
            try:
                images.append(Image.open(BytesIO(_b64.b64decode(b64))))
            except Exception as e:
                logger.warning(f"mmw image decode failed: {e}")
    if not images:
        raise RuntimeError("api.mmw.ink/nai 未返回图片")
    set_last_generated_image(images[0])
    return images


def _pil_to_mmw_b64(img: Image.Image) -> str:
    import base64 as _b64
    buf = BytesIO()
    out = img.convert("RGBA") if img.mode in ("RGBA", "P") else img.convert("RGB")
    out.save(buf, format="PNG")
    return _b64.b64encode(buf.getvalue()).decode("utf-8")


def call_api_mmw_action(action: str, image: Image.Image, api_key: str, model: str, prompt: str = "", negative_prompt: str = "", width: int = None, height: int = None, strength: float = None, noise: float = None, n_samples: int = 1, seed: int = 0, upscale_factor: int = 2, director_tool: str = "", mask: Image.Image = None, director_prompt: str = "", defry: int = 0) -> list[Image.Image]:
    import base64 as _b64

    config = API_PROVIDER_CONFIGS["mmw"]
    url = config["base_url"]
    neg = (negative_prompt or "").strip() or NAI_DEFAULT_UC
    image_b64 = _pil_to_mmw_b64(image)
    if width is None or height is None:
        width, height = image.size
    nai = {
        "action": "generate",
        "steps": 28,
        "scale": 5,
        "sampler": "k_euler_ancestral",
        "seed": max(0, int(seed or 0)),
        "n_samples": max(1, int(n_samples or 1)),
        "image": image_b64,
    }
    if action == "enhance":
        nai["action"] = "img2img"
        nai["strength"] = 0.2
        nai["noise"] = 0.0
    elif action == "variations":
        nai["action"] = "img2img"
        nai["strength"] = 0.5
        nai["noise"] = 0.0
        nai["n_samples"] = max(1, int(n_samples or 3))
    elif action == "upscale":
        nai["action"] = "upscale"
        nai["upscale_factor"] = max(2, int(upscale_factor or 2))
        nai.pop("steps", None)
        nai.pop("scale", None)
        nai.pop("sampler", None)
    elif action == "inpaint":
        if mask is None:
            raise RuntimeError("局部重绘需要遮罩图片")
        nai["action"] = "infill"
        nai["mask"] = _pil_to_mmw_b64(mask)
        nai["add_original_image"] = True
    elif action == "director":
        nai["action"] = director_tool or "augment-bg-removal"
        nai["defry"] = int(defry or 0)
        if director_prompt:
            nai["augment_prompt"] = director_prompt
    elif action.startswith("augment-"):
        nai["action"] = action
        nai["defry"] = int(defry or 0)
        if director_prompt:
            nai["augment_prompt"] = director_prompt
    if strength is not None and nai["action"] == "img2img":
        nai["strength"] = float(strength)
    if noise is not None and nai["action"] == "img2img":
        nai["noise"] = float(noise)

    payload = {
        "prompt": (prompt or "").strip(),
        "negative_prompt": neg,
        "model": model or "nai-diffusion-5-full",
        "size": f"{width}x{height}",
        "width": width,
        "height": height,
        "response_format": "b64_json",
        "nai": nai,
    }

    session = _make_session()
    try:
        resp = session.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            timeout=300,
        )
    except requests.exceptions.ConnectionError as e:
        logger.error(f"mmw action connection error: {e}")
        raise RuntimeError(f"api.mmw.ink/nai 不可达: {e}")
    except requests.exceptions.Timeout as e:
        logger.error(f"mmw action timeout: {e}")
        raise RuntimeError(f"api.mmw.ink/nai 请求超时: {e}")

    if resp.status_code >= 400:
        raise RuntimeError(f"api.mmw.ink/nai 错误 {resp.status_code}: {resp.text[:500]}")

    try:
        result = resp.json()
    except Exception as e:
        raise RuntimeError(f"api.mmw.ink/nai 响应解析失败: {e}")

    images = []
    for item in result.get("data", []) or []:
        b64 = item.get("b64_json") if isinstance(item, dict) else None
        if b64:
            try:
                images.append(Image.open(BytesIO(_b64.b64decode(b64))))
            except Exception as e:
                logger.warning(f"mmw action image decode failed: {e}")
    if not images:
        raise RuntimeError("api.mmw.ink/nai 未返回图片")
    set_last_generated_image(images[0])
    return images


def call_api_custom(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """调用自定义 OpenAI 兼容提供商（接口地址由设置 forge_api_custom_base_url 提供）"""
    import modules.shared as shared

    base_url = (getattr(shared.opts, "forge_api_custom_base_url", "") or "").rstrip("/")
    if not base_url:
        raise RuntimeError("未配置自定义提供商接口地址（Settings -> Forge Hidden Options -> forge_api_custom_base_url）")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "prompt": prompt,
        "n": n_iter * batch_size,
        "size": f"{width}x{height}",
    }
    if negative_prompt:
        payload["negative_prompt"] = negative_prompt

    logger.info(f"Custom provider: {base_url}/images/generations")
    return _call_openai_images_api(base_url + "/images/generations", headers, payload, n_iter * batch_size)


def _zhipu_token(api_key: str) -> str:
    """智谱 JWT：API Key 为 id.secret 时用 HS256 签名生成临时 token；否则原样返回。"""
    import base64 as _b64
    import hashlib
    import hmac

    api_key = (api_key or "").strip()
    if "." not in api_key:
        return api_key  # 已是 token 或直接可用
    key_id, secret = api_key.split(".", 1)
    now = int(time.time())

    def b64url(data: bytes) -> str:
        return _b64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")

    header = b64url(json.dumps({"alg": "HS256", "sign_type": "SIGN"}, separators=(",", ":")).encode("utf-8"))
    payload = b64url(json.dumps({"api_key": key_id, "exp": now + 3600, "timestamp": now}, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header}.{payload}"
    sig = b64url(hmac.new(secret.encode("utf-8"), signing_input.encode("utf-8"), hashlib.sha256).digest())
    return f"{signing_input}.{sig}"


def call_api_zhipu(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """调用智谱 BigModel CogView（images/generations），鉴权用 id.secret 签名 JWT。"""
    config = API_PROVIDER_CONFIGS["zhipu"]
    token = _zhipu_token(api_key)
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "prompt": prompt,
    }
    # cogview-4 系列支持 size；cogview-3-flash 固定尺寸不传
    if model and "cogview-4" in model:
        payload["size"] = f"{width}x{height}"
    if n_iter * batch_size > 1:
        payload["n"] = n_iter * batch_size

    logger.info(f"Zhipu: model={model}, size={payload.get('size', 'default')}")
    return _call_openai_images_api(config["base_url"], headers, payload, n_iter * batch_size)


def call_api_doubao(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """豆包（火山方舟 Seedream）：OpenAI 兼容 /images/generations"""
    config = API_PROVIDER_CONFIGS["doubao"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "prompt": prompt,
        "n": n_iter * batch_size,
        "size": f"{width}x{height}",
    }
    return _call_openai_images_api(config["base_url"], headers, payload, n_iter * batch_size)


def call_api_gemini(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """Gemini 图像生成：generateContent + inlineData（X-Goog-Api-Key）"""
    import base64 as _b64

    model = model or "gemini-2.0-flash-preview-image-generation"
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    headers = {"X-Goog-Api-Key": api_key, "Content-Type": "application/json"}
    sess = _make_session()
    try:
        resp = sess.post(url, headers=headers, json=payload, timeout=180)
        resp.raise_for_status()
        result = resp.json()
    except requests.exceptions.HTTPError as e:
        body = e.response.text if e.response is not None else str(e)
        raise RuntimeError(f"Gemini API error {e.response.status_code if e.response is not None else '?'}: {body}")
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
        raise RuntimeError(f"Gemini API 网络错误: {e}")

    images = []
    try:
        parts = result["candidates"][0]["content"]["parts"]
    except Exception:
        raise RuntimeError(f"Gemini 返回结构异常: {str(result)[:300]}")
    for p in parts:
        inline = p.get("inlineData") or {}
        data = inline.get("data")
        if data:
            try:
                images.append(Image.open(BytesIO(_b64.b64decode(data))))
            except Exception as e:
                logger.warning(f"Gemini 图片解码失败: {e}")
    if not images:
        raise RuntimeError("Gemini 未返回图片（可能被内容过滤拦截）")
    return images


def call_api_baidu(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """百度千帆 文生图：v2/images/generations（qwen-image / ernie-image / flux.1-schnell）"""
    config = API_PROVIDER_CONFIGS["baidu"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "prompt": prompt,
        "n": n_iter * batch_size,
    }
    # negative_prompt 仅 qwen-image 支持
    if negative_prompt and "qwen-image" in (model or ""):
        payload["negative_prompt"] = negative_prompt
    return _call_openai_images_api(config["base_url"], headers, payload, n_iter * batch_size)


def call_api_hunyuan(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """腾讯混元 生图：OpenAI 兼容 /v1/images/generations"""
    config = API_PROVIDER_CONFIGS["hunyuan"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "prompt": prompt,
        "n": n_iter * batch_size,
        "size": f"{width}x{height}",
    }
    return _call_openai_images_api(config["base_url"], headers, payload, n_iter * batch_size)


def call_api_spark(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """讯飞星火生图：OpenAI 兼容 /v1/images/generations"""
    config = API_PROVIDER_CONFIGS["spark"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "prompt": prompt, "n": n_iter * batch_size}
    return _call_openai_images_api(config["base_url"], headers, payload, n_iter * batch_size)


def call_api_siliconflow(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """硅基流动：OpenAI 兼容（image_size），响应为 {images:[{url}]}"""
    config = API_PROVIDER_CONFIGS["siliconflow"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "prompt": prompt, "image_size": f"{width}x{height}", "batch_size": n_iter * batch_size}
    sess = _make_session()
    try:
        resp = sess.post(config["base_url"], headers=headers, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), timeout=180)
        resp.raise_for_status()
        result = resp.json()
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"硅基流动 API error {e.response.status_code if e.response is not None else '?'}: {(e.response.text if e.response is not None else '')[:400]}")
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
        raise RuntimeError(f"硅基流动 网络错误: {e}")
    images = []
    for item in (result.get("images") or result.get("data") or []):
        if isinstance(item, dict) and item.get("url"):
            images.append(_download_image(item["url"]))
    if not images:
        raise RuntimeError(f"硅基流动未返回图片: {str(result)[:300]}")
    return images


def call_api_nvidia_nim(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """NVIDIA NIM：OpenAI 兼容 /v1/images/generations"""
    config = API_PROVIDER_CONFIGS["nvidia_nim"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "prompt": prompt, "n": n_iter * batch_size, "size": f"{width}x{height}"}
    return _call_openai_images_api(config["base_url"], headers, payload, n_iter * batch_size)


def call_api_stability(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """Stability AI v2beta：响应为原始图片字节（Accept: image/*）"""
    model = model or "ultra"
    url = f"https://api.stability.ai/v2beta/stable-image/generate/{model}"
    headers = {"Authorization": f"Bearer {api_key}", "Accept": "image/*"}
    form = {"prompt": prompt, "aspect_ratio": "1:1", "output_format": "png"}
    sess = _make_session()
    images = []
    for _ in range(n_iter * batch_size):
        try:
            resp = sess.post(url, headers=headers, data=form, timeout=180)
            resp.raise_for_status()
        except requests.exceptions.HTTPError as e:
            raise RuntimeError(f"Stability API error {e.response.status_code if e.response is not None else '?'}: {(e.response.text if e.response is not None else '')[:400]}")
        images.append(Image.open(BytesIO(resp.content)))
    return images


def call_api_minimax(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """MiniMax 生图：响应 data.image_urls"""
    config = API_PROVIDER_CONFIGS["minimax"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "prompt": prompt, "aspect_ratio": "1:1"}
    sess = _make_session()
    try:
        resp = sess.post(config["base_url"], headers=headers, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), timeout=180)
        resp.raise_for_status()
        result = resp.json()
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"MiniMax API error {e.response.status_code if e.response is not None else '?'}: {(e.response.text if e.response is not None else '')[:400]}")
    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
        raise RuntimeError(f"MiniMax 网络错误: {e}")
    urls = (result.get("data") or {}).get("image_urls") or []
    images = [_download_image(u) for u in urls]
    if not images:
        raise RuntimeError(f"MiniMax未返回图片: {str(result)[:300]}")
    return images


def call_api_ideogram(prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    """Ideogram：POST /generate，响应 data[].data[].base64"""
    import base64 as _b64
    config = API_PROVIDER_CONFIGS["ideogram"]
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    images = []
    for _ in range(n_iter * batch_size):
        payload = {"image_request": {"prompt": prompt, "model": model or "V_2", "aspect_ratio": "1:1"}}
        try:
            resp = _make_session().post(config["base_url"], headers=headers, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), timeout=180)
            resp.raise_for_status()
            result = resp.json()
        except requests.exceptions.HTTPError as e:
            raise RuntimeError(f"Ideogram API error {e.response.status_code if e.response is not None else '?'}: {(e.response.text if e.response is not None else '')[:400]}")
        for block in result.get("data", []):
            for item in block.get("data", []):
                if item.get("base64"):
                    images.append(Image.open(BytesIO(_b64.b64decode(item["base64"]))))
    if not images:
        raise RuntimeError("Ideogram未返回图片")
    return images


def generate_with_api(provider: str, prompt: str, negative_prompt: str, api_key: str, model: str, width: int, height: int, n_iter: int, batch_size: int, reference_images: list[Image.Image] = None) -> list[Image.Image]:
    if provider == "modelscope":
        return call_api_modelscope(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "dashscope":
        return call_api_dashscope(prompt, api_key, model, width, height, n_iter, batch_size)
    elif provider == "pixapi":
        return call_api_pixapi(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "openai":
        return call_api_openai(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "novelai":
        return call_api_novelai(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "mmw":
        return call_api_mmw(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "custom":
        return call_api_custom(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "zhipu":
        return call_api_zhipu(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "doubao":
        return call_api_doubao(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "gemini":
        return call_api_gemini(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "baidu":
        return call_api_baidu(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "hunyuan":
        return call_api_hunyuan(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "spark":
        return call_api_spark(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "siliconflow":
        return call_api_siliconflow(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "nvidia_nim":
        return call_api_nvidia_nim(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "stability":
        return call_api_stability(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "minimax":
        return call_api_minimax(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    elif provider == "ideogram":
        return call_api_ideogram(prompt, negative_prompt, api_key, model, width, height, n_iter, batch_size, reference_images)
    else:
        raise ValueError(f"Unknown API provider: {provider}")