import logging
import os.path
from functools import partial

import gradio as gr
import torch
from gradio.context import Context
from rich import print_json

from backend import memory_management
from backend.args import dynamic_args
from backend.logging import setup_logger
from modules import (
    infotext_utils,
    paths,
    processing,
    sd_models,
    shared,
    shared_items,
    ui_common,
)
from modules_forge.presets import PresetArch, is_video, use_distill, use_shift
from modules_forge.api_providers import (
    ApiProvider,
    fetch_models_from_api,
    set_session_api_key,
    get_session_api_key,
    get_last_generated_image,
    set_last_generated_image,
    set_mmw_base_image,
    call_api_mmw_action,
)

logger = logging.getLogger("ui_models")
setup_logger(logger)

ui_forge_preset: gr.Radio
ui_checkpoint: gr.Dropdown
ui_vae: gr.Dropdown
ui_refresh_checkpoint: gr.Button
ui_forge_unet_dtype: gr.Radio

ui_model_mode: gr.Dropdown
ui_api_provider: gr.Dropdown
ui_api_key: gr.Textbox
ui_api_model: gr.Dropdown

forge_unet_storage_dtype_options: dict[str, tuple[torch.dtype, bool]] = {
    "Automatic": (None, False),
    "Automatic (fp16 LoRA)": (None, True),
    "float8-e4m3fn": (torch.float8_e4m3fn, False),
    "float8-e4m3fn (fp16 LoRA)": (torch.float8_e4m3fn, True),
    "float8-e5m2": (torch.float8_e5m2, False),
    "float8-e5m2 (fp16 LoRA)": (torch.float8_e5m2, True),
}

if memory_management.bnb_enabled():
    forge_unet_storage_dtype_options.update(
        {
            "bnb-nf4": ("nf4", False),
            "bnb-nf4 (fp16 LoRA)": ("nf4", True),
            "bnb-fp4": ("fp4", False),
            "bnb-fp4 (fp16 LoRA)": ("fp4", True),
        }
    )


module_list: dict[str, os.PathLike] = {}


def make_checkpoint_manager_ui():
    global ui_forge_preset, ui_checkpoint, ui_vae, ui_refresh_checkpoint, ui_forge_unet_dtype
    global ui_model_mode, ui_api_provider, ui_api_key, ui_api_model

    if shared.opts.sd_model_checkpoint in [None, "None", "none", ""]:
        if len(sd_models.checkpoints_list) == 0:
            sd_models.list_models()
        if len(sd_models.checkpoints_list) > 0:
            shared.opts.set("sd_model_checkpoint", next(iter(sd_models.checkpoints_list.values())).name)

    # --- Mode toggle ---
    ui_model_mode = gr.Dropdown(
        label="模型模式",
        choices=["开源模型", "API模型"],
        value=lambda: "API模型" if shared.opts.forge_model_mode == "api" else "开源模型",
        elem_id="forge_model_mode",
    )

    # --- Local (open source) model section ---
    ui_forge_preset = gr.Dropdown(
        label="UI Preset",
        value=lambda: shared.opts.forge_preset,
        choices=PresetArch.choices(),
        elem_id="forge_ui_preset",
    )

    ui_checkpoint = gr.Dropdown(
        label="Checkpoint",
        value=None, choices=None,
        elem_id="setting_sd_model_checkpoint",
        elem_classes=["model_selection"],
    )

    ui_vae = gr.Dropdown(
        label="VAE / Text Encoder",
        value=None, choices=None,
        multiselect=True,
        elem_id="setting_sd_modules",
        elem_classes=["model_selection"],
    )

    def refresh_model_list():
        ckpt_list, vae_list = refresh_models()
        return [gr.update(choices=ckpt_list), gr.update(choices=vae_list)]

    refresh_button = ui_common.ToolButton(value=ui_common.refresh_symbol, elem_id="forge_refresh_checkpoint", tooltip="Refresh")
    ui_refresh_checkpoint = refresh_button
    refresh_button.click(fn=refresh_model_list, outputs=[ui_checkpoint, ui_vae], queue=False)
    Context.root_block.load(fn=refresh_model_list, outputs=[ui_checkpoint, ui_vae], queue=False)

    ui_forge_unet_dtype = gr.Dropdown(
        label="Diffusion in Low Bits",
        value=lambda: shared.opts.forge_unet_storage_dtype,
        choices=list(forge_unet_storage_dtype_options.keys()),
        elem_id="forge_ui_dtype",
    )

    ui_checkpoint.input(checkpoint_change, inputs=[ui_checkpoint, ui_forge_preset], queue=False, show_progress=False)
    ui_vae.input(modules_change, inputs=[ui_vae, ui_forge_preset], queue=False, show_progress=False)
    ui_forge_unet_dtype.input(dtype_change, inputs=[ui_forge_unet_dtype, ui_forge_preset], queue=False, show_progress=False)

    # --- 当前提供商的 key（一律从 per-provider map 读取） ---
    def _current_provider_api_key() -> str:
        provider = shared.opts.forge_api_provider or ""
        return ((shared.opts.forge_api_keys_map or {}).get(provider, "") or "").strip()

    # --- API model section ---
    ui_api_provider = gr.Dropdown(
        label="API Provider",
        choices=ApiProvider.choices(),
        value=lambda: shared.opts.forge_api_provider or "modelscope",
        elem_id="forge_api_provider",
    )

    ui_api_key = gr.Textbox(
        label="API Key",
        value=lambda: _current_provider_api_key(),  # 按当前 Provider 从 per-provider map 读取
        placeholder="输入你的 API Key 或 Token",
        type="text",  # 明文显示密钥（按需求不再遮蔽）
        lines=1,      # 仅一行
        max_lines=1,  # 不允许换行
        elem_id="forge_api_key",
    )

    ui_api_model = gr.Dropdown(
        label="API Model",
        choices=[],  # gradio 4 的 choices 必须为静态列表，运行时用 gr.update 填充
        value=lambda: ((shared.opts.forge_api_models_map or {}).get(shared.opts.forge_api_provider or "", {}) or {}).get("model", None),
        allow_custom_value=True,  # 允许手动输入自定义模型名（不在刷新列表里也能用并保存）
        elem_id="forge_api_model",
    )

    ui_api_model_refresh = ui_common.ToolButton(
        value=ui_common.refresh_symbol,
        elem_id="forge_api_model_refresh",
        tooltip="从 API 刷新模型列表",
    )

    # 自定义提供商（选择 custom 时显示）：名称与接口地址，填写后固化到配置，启动时自动读取
    ui_api_custom_name = gr.Textbox(
        label="自定义提供商名称",
        value=lambda: shared.opts.forge_api_custom_name or "",
        placeholder="例如: MyProvider",
        lines=1,
        elem_id="forge_api_custom_name",
    )
    ui_api_custom_base = gr.Textbox(
        label="自定义接口地址 (Base URL)",
        value=lambda: shared.opts.forge_api_custom_base_url or "",
        placeholder="例如: https://api.example.com/v1",
        lines=1,      # 仅一行
        max_lines=1,  # 不允许换行
        elem_id="forge_api_custom_base",
    )

    mmw_action_titles = {
        "enhance": "精修",
        "variations": "生成变体",
        "upscale": "放大",
        "base": "设为底图",
        "edit": "编辑图片",
        "inpaint": "局部重绘",
        "director": "Director Tools",
    }
    mmw_director_tools = {
        "去背景": "augment-bg-removal",
        "线稿": "augment-lineart",
        "草图": "augment-sketch",
        "上色": "augment-colorize",
        "表情": "augment-emotion",
        "去杂物": "augment-declutter",
    }

    ui_mmw_actions = gr.Row(visible=False, elem_id="mmw_actions", elem_classes=["mmw-actions-row"])
    with ui_mmw_actions:
        mmw_action_buttons = {}
        for _action, _title in mmw_action_titles.items():
            mmw_action_buttons[_action] = gr.Button(_title, size="sm")

    mmw_action_state = gr.State("")
    ui_mmw_modal = gr.Group(visible=True, elem_classes=["mmw-modal-overlay"], elem_id="mmw_modal")
    with ui_mmw_modal:
        with gr.Group(elem_classes=["mmw-modal-panel"]):
            with gr.Row():
                ui_mmw_title = gr.Markdown("mmw 后处理")
                ui_mmw_close = gr.Button("关闭", size="sm", scale=0)
            ui_mmw_source = gr.Radio(choices=["使用生成的图片", "用户上传"], value="使用生成的图片", label="图片来源")
            ui_mmw_upload_image = gr.Image(label="上传图片", type="pil", sources=["upload", "clipboard"], visible=False)
            ui_mmw_prompt = gr.Textbox(label="Prompt", lines=2)
            ui_mmw_negative = gr.Textbox(label="Negative Prompt", lines=2)
            with gr.Row():
                ui_mmw_strength = gr.Slider(0.0, 1.0, value=0.2, step=0.05, label="强度", visible=False, elem_id="mmw_field_strength")
                ui_mmw_samples = gr.Slider(1, 4, value=1, step=1, label="数量", visible=False, elem_id="mmw_field_samples")
                ui_mmw_upscale = gr.Dropdown(choices=[2, 4], value=2, label="放大倍率", visible=False, elem_id="mmw_field_upscale")
                ui_mmw_defry = gr.Slider(0, 4, value=0, step=1, label="Defry", visible=False, elem_id="mmw_field_defry")
            ui_mmw_director_tool = gr.Dropdown(choices=list(mmw_director_tools.keys()), value=list(mmw_director_tools.keys())[0], label="Director Tool", visible=False, elem_id="mmw_field_director")
            ui_mmw_mask = gr.Image(label="遮罩（上传黑白图，白色为重绘区域）", type="pil", sources=["upload", "clipboard"], visible=False, elem_id="mmw_field_mask")
            ui_mmw_editor = gr.Image(label="编辑图片（上传替换）", type="pil", sources=["upload", "clipboard"], visible=False, elem_id="mmw_field_editor")
            ui_mmw_run = gr.Button("执行", variant="primary")
            ui_mmw_status = gr.Markdown("")
            ui_mmw_result = gr.Gallery(label="结果", columns=4)

    # Apply initial visibility based on saved mode
    is_api_mode = (shared.opts.forge_model_mode == "api")
    ui_forge_preset.visible = not is_api_mode
    ui_checkpoint.visible = not is_api_mode
    ui_vae.visible = not is_api_mode
    ui_refresh_checkpoint.visible = not is_api_mode
    ui_forge_unet_dtype.visible = not is_api_mode
    ui_api_provider.visible = is_api_mode
    ui_api_key.visible = is_api_mode
    ui_api_model.visible = is_api_mode
    ui_api_model_refresh.visible = is_api_mode
    _is_custom_provider = (shared.opts.forge_api_provider or "") == "custom"
    _is_mmw_provider = (shared.opts.forge_api_provider or "") == "mmw"
    ui_api_custom_name.visible = is_api_mode and _is_custom_provider
    ui_api_custom_base.visible = is_api_mode and _is_custom_provider
    ui_mmw_actions.visible = is_api_mode and _is_mmw_provider

    # --- 每个 Provider 独立 key：迁移旧值 + 启动时同步当前提供商 ---
    _keys_map = dict(shared.opts.forge_api_keys_map or {})
    if not _keys_map and getattr(shared.opts, "forge_api_key", ""):
        # 旧版单值 key 归入 openai 提供商（此前在前端 openai 下输入）
        _keys_map = {"openai": shared.opts.forge_api_key}
        shared.opts.set("forge_api_keys_map", _keys_map)
    _models_map = dict(shared.opts.forge_api_models_map or {})
    if not _models_map and getattr(shared.opts, "forge_api_model", ""):
        # 旧版单值模型归入当前提供商
        _models_map = {shared.opts.forge_api_provider or "": {"models": [], "model": shared.opts.forge_api_model}}
        shared.opts.set("forge_api_models_map", _models_map)
    # 当前提供商的 key 同步到 forge_api_key（未配置则为空，避免串用其他供应商的 key）
    _cur_provider = shared.opts.forge_api_provider or ""
    _target_key = _keys_map.get(_cur_provider, "") if _keys_map else ""
    if getattr(shared.opts, "forge_api_key", "") != _target_key:
        shared.opts.set("forge_api_key", _target_key)
        shared.opts.save(shared.config_filename)

    # --- Wire mode toggle ---
    def on_mode_change(mode: str):
        is_local = (mode == "开源模型")
        is_custom = (shared.opts.forge_api_provider or "") == "custom"
        is_mmw = (shared.opts.forge_api_provider or "") == "mmw"
        shared.opts.set("forge_model_mode", "local" if is_local else "api")
        return [
            gr.update(visible=is_local),
            gr.update(visible=is_local),
            gr.update(visible=is_local),
            gr.update(visible=is_local),
            gr.update(visible=is_local),
            gr.update(visible=not is_local),
            gr.update(visible=not is_local),
            gr.update(visible=not is_local),
            gr.update(visible=not is_local),
            gr.update(visible=not is_local and is_custom),
            gr.update(visible=not is_local and is_custom),
            gr.update(visible=not is_local and is_mmw),
        ]

    ui_model_mode.change(
        fn=on_mode_change,
        inputs=[ui_model_mode],
        outputs=[ui_forge_preset, ui_checkpoint, ui_vae, ui_refresh_checkpoint, ui_forge_unet_dtype,
                 ui_api_provider, ui_api_key, ui_api_model, ui_api_model_refresh,
                 ui_api_custom_name, ui_api_custom_base, ui_mmw_actions],
        queue=False,
        show_progress=False,
        _js="() => { const el = document.getElementById('mmw_modal'); if (el) el.classList.remove('mmw-open'); }",
    )

    # --- Wire API provider change ---
    def on_api_provider_change(provider: str):
        if provider is None:
            provider = "modelscope"
        shared.opts.set("forge_api_provider", provider)
        # 读取该提供商自己的 key（per-provider map；未配置则为空白），同步到会话与 forge_api_key
        api_key = _current_provider_api_key()
        set_session_api_key(api_key)
        if getattr(shared.opts, "forge_api_key", "") != api_key:
            shared.opts.set("forge_api_key", api_key)
            shared.opts.save(shared.config_filename)
        # 加载该供应商已固化保存的模型列表与选中项（不重新请求 API，仅点刷新才重新获取）
        models_map = shared.opts.forge_api_models_map or {}
        entry = models_map.get(provider) or {}
        is_custom = (provider == "custom")
        is_mmw = (provider == "mmw")
        return [
            gr.update(choices=list(entry.get("models", []) or []), value=entry.get("model", None)),
            gr.update(value=api_key),
            gr.update(visible=is_custom),
            gr.update(visible=is_custom),
            gr.update(visible=is_mmw),
        ]

    ui_api_provider.change(
        fn=on_api_provider_change,
        inputs=[ui_api_provider],
        outputs=[ui_api_model, ui_api_key, ui_api_custom_name, ui_api_custom_base, ui_mmw_actions],
        queue=False,
        show_progress=False,
        _js="() => { const el = document.getElementById('mmw_modal'); if (el) el.classList.remove('mmw-open'); }",
    )

    def on_api_model_change(model: str):
        try:
            provider = shared.opts.forge_api_provider or ""
            models_map = dict(shared.opts.forge_api_models_map or {})
            entry = dict(models_map.get(provider) or {})
            entry["model"] = model or ""
            # 手动输入的自定义模型名加入列表（固化显示，下次下拉可见）
            models = list(entry.get("models", []) or [])
            if model and model not in models:
                models.append(model)
                entry["models"] = models
            models_map[provider] = entry
            shared.opts.set("forge_api_models_map", models_map)
            shared.opts.set("forge_api_model", model or "")
            shared.opts.save(shared.config_filename)
        except Exception as e:
            print(f"⚠️ API Model 保存到配置失败: {e}")

    ui_api_model.change(
        fn=on_api_model_change,
        inputs=[ui_api_model],
        queue=False,
        show_progress=False,
    )

    # --- Save API key on change (按当前 Provider 独立保存 + 持久化) ---
    def on_api_key_save(key: str):
        set_session_api_key(key)
        try:
            provider = shared.opts.forge_api_provider or ""
            keys_map = dict(shared.opts.forge_api_keys_map or {})
            keys_map[provider] = key or ""
            shared.opts.set("forge_api_keys_map", keys_map)
            shared.opts.set("forge_api_key", key or "")
            shared.opts.save(shared.config_filename)  # config.json 已被 gitignore，不会入库
        except Exception as e:
            print(f"⚠️ API Key 保存到配置失败: {e}")

    ui_api_key.change(
        fn=on_api_key_save,
        inputs=[ui_api_key],
        queue=False,
        show_progress=False,
    )

    # 自定义提供商字段保存（填写后固化到配置文件，重启自动读取显示）
    def on_custom_name_save(name: str):
        try:
            shared.opts.set("forge_api_custom_name", name or "")
            shared.opts.save(shared.config_filename)
        except Exception as e:
            print(f"⚠️ 自定义提供商名称保存失败: {e}")

    def on_custom_base_save(base: str):
        try:
            shared.opts.set("forge_api_custom_base_url", base or "")
            shared.opts.save(shared.config_filename)
        except Exception as e:
            print(f"⚠️ 自定义接口地址保存失败: {e}")

    ui_api_custom_name.change(fn=on_custom_name_save, inputs=[ui_api_custom_name], queue=False, show_progress=False)
    ui_api_custom_base.change(fn=on_custom_base_save, inputs=[ui_api_custom_base], queue=False, show_progress=False)

    # --- Refresh API model list from remote ---
    def on_api_model_refresh(api_key_value: str):
        provider = shared.opts.forge_api_provider or "modelscope"
        api_key = api_key_value or ""
        if not api_key:
            gr.Info("请先输入 API Key")
            return gr.update(choices=[], value=None)
        models, from_api = fetch_models_from_api(provider, api_key)
        # Store API key in memory (not persisted to disk)
        set_session_api_key(api_key)
        models_map = shared.opts.forge_api_models_map or {}
        entry = models_map.get(provider) or {}
        current_model = entry.get("model") or shared.opts.forge_api_model or ""
        if current_model in models:
            value = current_model
        else:
            value = models[0] if models else ""
        if models:
            if from_api:
                gr.Info(f"已从 API 获取 {len(models)} 个模型")
            else:
                gr.Info(f"已加载预设模型列表（{len(models)} 个）")
        else:
            gr.Info("未获取到模型，请检查 API Key 和网络连接，查看运行日志获取详细信息")
        # 固化存储：模型列表与选中项按提供商保存；切换供应商时直接复用，仅点刷新才重新获取
        try:
            models_map = dict(shared.opts.forge_api_models_map or {})
            models_map[provider] = {"models": models, "model": value}
            shared.opts.set("forge_api_models_map", models_map)
            shared.opts.set("forge_api_model", value or "")
            shared.opts.save(shared.config_filename)
        except Exception as e:
            print(f"⚠️ API Model 固化存储失败: {e}")
        return gr.update(choices=models, value=value)

    ui_api_model_refresh.click(
        fn=on_api_model_refresh,
        inputs=[ui_api_key],
        outputs=[ui_api_model],
        queue=False,
        show_progress=True,
    )

    def _extract_pil(value):
        if value is None:
            return None
        if isinstance(value, dict):
            for _key in ("composite", "image", "mask"):
                _item = value.get(_key)
                if _item is not None:
                    return _item
            return None
        return value

    mmw_field_ids = [
        "mmw_field_strength",
        "mmw_field_samples",
        "mmw_field_upscale",
        "mmw_field_defry",
        "mmw_field_director",
        "mmw_field_mask",
        "mmw_field_editor",
    ]
    mmw_action_fields = {
        "enhance": ["mmw_field_strength"],
        "variations": ["mmw_field_strength", "mmw_field_samples"],
        "upscale": ["mmw_field_upscale"],
        "base": [],
        "edit": ["mmw_field_editor"],
        "inpaint": ["mmw_field_mask"],
        "director": ["mmw_field_director", "mmw_field_defry"],
    }

    def _mmw_js(action: str):
        all_fields = repr(mmw_field_ids)
        show_fields = repr(mmw_action_fields.get(action, []))
        return (
            "() => {"
            " const modal = document.getElementById('mmw_modal'); if (modal) modal.classList.add('mmw-open');"
            f" const all = {all_fields};"
            " all.forEach(id => { const e = document.getElementById(id); if (e) e.style.display = 'none'; });"
            f" const show = {show_fields};"
            " show.forEach(id => { const e = document.getElementById(id); if (e) e.style.display = ''; });"
            " }"
        )

    mmw_open_outputs = [
        mmw_action_state,
        ui_mmw_title,
        ui_mmw_source,
        ui_mmw_upload_image,
        ui_mmw_result,
        ui_mmw_status,
    ]

    def _mmw_open(action: str):
        return (
            action,
            gr.update(value=f"### {mmw_action_titles.get(action, action)}"),
            gr.update(value="使用生成的图片"),
            gr.update(value=None, visible=False),
            gr.update(value=[]),
            gr.update(value=""),
        )

    def _mmw_close():
        return None

    def _mmw_source_change(source: str):
        _generated = source == "使用生成的图片"
        return gr.update(visible=not _generated)

    def _mmw_run(action, source, upload_image, prompt, negative, strength, samples, upscale, defry, director_tool, mask_value, editor_value):
        try:
            _image = get_last_generated_image() if source == "使用生成的图片" else _extract_pil(upload_image)
            if _image is None:
                gr.Warning("请选择或上传图片")
                return gr.update(), gr.update()
            if action == "base":
                set_mmw_base_image(_image)
                return gr.update(value=[_image]), gr.update(value="已设为底图")
            if action == "edit":
                _edited = _extract_pil(editor_value) or _image
                set_last_generated_image(_edited)
                return gr.update(value=[_edited]), gr.update(value="已保存编辑结果")
            _api_key = ((shared.opts.forge_api_keys_map or {}).get("mmw", "") or get_session_api_key() or getattr(shared.opts, "forge_api_key", "") or "").strip()
            if not _api_key:
                gr.Warning("请先填写 mmw 的 API Key")
                return gr.update(), gr.update(value="缺少 API Key")
            _model = getattr(shared.opts, "forge_api_model", "") or "nai-diffusion-5-full"
            _width, _height = _image.size
            _kwargs = {
                "api_key": _api_key,
                "model": _model,
                "prompt": prompt or "",
                "negative_prompt": negative or "",
                "width": _width,
                "height": _height,
            }
            if action == "inpaint":
                _mask = mask_value.get("mask") if isinstance(mask_value, dict) else mask_value
                if _mask is None:
                    gr.Warning("局部重绘需要遮罩")
                    return gr.update(), gr.update(value="缺少遮罩")
                _images = call_api_mmw_action("inpaint", _image, mask=_mask, **_kwargs)
            elif action == "director":
                _images = call_api_mmw_action(
                    "director",
                    _image,
                    director_tool=mmw_director_tools.get(director_tool, "augment-bg-removal"),
                    director_prompt=prompt or "",
                    defry=int(defry or 0),
                    **_kwargs,
                )
            else:
                if action == "enhance":
                    _strength, _samples = 0.2, 1
                elif action == "variations":
                    _strength, _samples = 0.5, 3
                else:
                    _strength, _samples = float(strength or 0), int(samples or 1)
                _images = call_api_mmw_action(
                    action,
                    _image,
                    strength=_strength,
                    noise=0.0,
                    n_samples=_samples,
                    upscale_factor=int(upscale or 2),
                    **_kwargs,
                )
            return gr.update(value=_images), gr.update(value=f"完成，共 {len(_images)} 张")
        except Exception as e:
            logger.exception("mmw action failed")
            gr.Warning(str(e))
            return gr.update(), gr.update(value=f"失败: {e}")

    for _action, _button in mmw_action_buttons.items():
        _button.click(
            fn=partial(_mmw_open, action=_action),
            inputs=[],
            outputs=mmw_open_outputs,
            queue=False,
            show_progress=False,
            _js=_mmw_js(_action),
        )

    ui_mmw_close.click(
        fn=_mmw_close,
        inputs=[],
        outputs=[],
        queue=False,
        show_progress=False,
        _js="() => { const el = document.getElementById('mmw_modal'); if (el) el.classList.remove('mmw-open'); }",
    )
    ui_mmw_source.change(fn=_mmw_source_change, inputs=[ui_mmw_source], outputs=[ui_mmw_upload_image], queue=False, show_progress=False)
    ui_mmw_run.click(
        fn=_mmw_run,
        inputs=[mmw_action_state, ui_mmw_source, ui_mmw_upload_image, ui_mmw_prompt, ui_mmw_negative, ui_mmw_strength, ui_mmw_samples, ui_mmw_upscale, ui_mmw_defry, ui_mmw_director_tool, ui_mmw_mask, ui_mmw_editor],
        outputs=[ui_mmw_result, ui_mmw_status],
        show_progress=True,
    )

    # 启动时从配置加载当前供应商已固化的模型列表与选中项
    Context.root_block.load(
        fn=lambda: gr.update(
            choices=list(((shared.opts.forge_api_models_map or {}).get(shared.opts.forge_api_provider or "", {}) or {}).get("models", []) or []),
            value=((shared.opts.forge_api_models_map or {}).get(shared.opts.forge_api_provider or "", {}) or {}).get("model", None),
        ),
        outputs=[ui_api_model],
        queue=False,
    )


def find_files_with_extensions(base_path: os.PathLike, extensions: list[str]) -> dict[str, os.PathLike]:
    found_files = {}
    for root, _, files in os.walk(base_path):
        for file in files:
            if any(file.endswith(ext) for ext in extensions):
                full_path = os.path.join(root, file)
                found_files[file] = full_path
    return found_files


def refresh_models() -> tuple[list[os.PathLike], list[os.PathLike]]:
    shared_items.refresh_checkpoints()
    ckpt_list = shared_items.list_checkpoint_tiles(shared.opts.sd_checkpoint_dropdown_use_short)

    file_extensions = ("ckpt", "pt", "pth", "bin", "safetensors", "sft", "gguf")

    module_list.clear()

    module_paths: set[os.PathLike] = {
        os.path.abspath(os.path.join(paths.models_path, "VAE")),
        os.path.abspath(os.path.join(paths.models_path, "text_encoder")),
        *shared.cmd_opts.vae_dirs,
        *shared.cmd_opts.text_encoder_dirs,
    }

    for vae_path in module_paths:
        vae_files = find_files_with_extensions(vae_path, file_extensions)
        module_list.update(vae_files)

    return sorted(ckpt_list), sorted(module_list.keys())


def refresh_model_loading_parameters(*, refresh: bool = True):
    if not refresh:
        return

    from modules.sd_models import model_data, select_checkpoint

    checkpoint_info = select_checkpoint()
    if checkpoint_info is None:
        logger.critical('You do not have any model... Please download models to "models/Stable-diffusion"')
        return

    unet_storage_dtype, lora_fp16 = forge_unet_storage_dtype_options.get(shared.opts.forge_unet_storage_dtype, (None, False))

    model_data.forge_loading_parameters = dict(checkpoint_info=checkpoint_info, additional_modules=shared.opts.forge_additional_modules, unet_storage_dtype=unet_storage_dtype)

    ckpt: str = checkpoint_info.filename
    modules: list[str] = [os.path.basename(x) for x in shared.opts.forge_additional_modules]
    dtype = str(unet_storage_dtype or [torch.float16, torch.bfloat16])

    logger.info("Model Selected:")
    print_json(data=dict(checkpoint=os.path.basename(ckpt), modules=modules, dtype=dtype))

    if ckpt.endswith(("gguf", "GGUF")) and not lora_fp16:
        logger.warning("GGUF requires fp16 LoRA ; overriding option")
        lora_fp16 = True

    dynamic_args.online_lora = lora_fp16
    logger.info(f"Patch LoRAs on-the-fly: {lora_fp16}")
    if not ckpt.endswith(("gguf", "GGUF")) and lora_fp16:
        logger.warning("on-the-fly WILL be slower ; enable only if you know what you are doing")

    processing.need_global_unload = True


def checkpoint_change(ckpt_name: str, preset: str, save=True, refresh=True) -> bool:
    """`ckpt_name` accepts valid aliases; returns `True` if checkpoint changed"""
    new_ckpt_info = sd_models.get_closet_checkpoint_match(ckpt_name)
    current_ckpt_info = sd_models.get_closet_checkpoint_match(getattr(shared.opts, "sd_model_checkpoint", ""))
    if new_ckpt_info == current_ckpt_info:
        return False

    shared.opts.set("sd_model_checkpoint", ckpt_name)
    if preset is not None:
        shared.opts.set(f"forge_checkpoint_{preset}", ckpt_name)

    if save:
        shared.opts.save(shared.config_filename)
    refresh_model_loading_parameters(refresh=refresh)
    return True


def modules_change(module_values: list, preset: str, save=True, refresh=True) -> bool:
    """`module_values` accepts file paths or just the module names; returns `True` if modules changed"""
    modules = []
    for v in module_values:
        module_name = os.path.basename(v)  # If the input is a filepath, extract the filename
        if module_name in module_list:
            modules.append(module_list[module_name])
    modules.sort()

    # skip further processing if value unchanged
    if modules == getattr(shared.opts, "forge_additional_modules", []):
        return False

    shared.opts.set("forge_additional_modules", modules)
    if preset is not None:
        shared.opts.set(f"forge_additional_modules_{preset}", modules)

    if save:
        shared.opts.save(shared.config_filename)
    refresh_model_loading_parameters(refresh=refresh)
    return True


def dtype_change(dtype: str, preset: str, save=True, refresh=True) -> bool:
    shared.opts.set("forge_unet_storage_dtype", dtype)
    if preset is not None:
        shared.opts.set(f"forge_unet_storage_dtype_{preset}", dtype)

    if save:
        shared.opts.save(shared.config_filename)
    refresh_model_loading_parameters(refresh=refresh)
    return True


def get_a1111_ui_component(tab: str, label: str) -> gr.components.Component:
    fields = infotext_utils.paste_fields[tab]["fields"]
    for f in fields:
        if f.label == label or f.api == label:
            return f.component


def forge_main_entry():
    ui_txt2img_steps = get_a1111_ui_component("txt2img", "Steps")
    ui_txt2img_hr_steps = get_a1111_ui_component("txt2img", "Hires steps")
    ui_img2img_steps = get_a1111_ui_component("img2img", "Steps")

    ui_txt2img_sampler = get_a1111_ui_component("txt2img", "sampler_name")
    ui_img2img_sampler = get_a1111_ui_component("img2img", "sampler_name")
    ui_txt2img_scheduler = get_a1111_ui_component("txt2img", "scheduler")
    ui_img2img_scheduler = get_a1111_ui_component("img2img", "scheduler")

    ui_txt2img_width = get_a1111_ui_component("txt2img", "Size-1")
    ui_img2img_width = get_a1111_ui_component("img2img", "Size-1")
    ui_txt2img_height = get_a1111_ui_component("txt2img", "Size-2")
    ui_img2img_height = get_a1111_ui_component("img2img", "Size-2")

    ui_txt2img_cfg = get_a1111_ui_component("txt2img", "CFG scale")
    ui_txt2img_hr_cfg = get_a1111_ui_component("txt2img", "Hires CFG Scale")
    ui_img2img_cfg = get_a1111_ui_component("img2img", "CFG scale")

    ui_txt2img_distilled_cfg = get_a1111_ui_component("txt2img", "Distilled CFG Scale")
    ui_txt2img_hr_distilled_cfg = get_a1111_ui_component("txt2img", "Hires Distilled CFG Scale")
    ui_img2img_distilled_cfg = get_a1111_ui_component("img2img", "Distilled CFG Scale")

    ui_txt2img_batch_size = get_a1111_ui_component("txt2img", "Batch size")
    ui_img2img_batch_size = get_a1111_ui_component("img2img", "Batch size")

    output_targets = [
        ui_checkpoint,
        ui_vae,
        ui_forge_unet_dtype,
        ui_txt2img_steps,
        ui_txt2img_hr_steps,
        ui_img2img_steps,
        ui_txt2img_sampler,
        ui_img2img_sampler,
        ui_txt2img_scheduler,
        ui_img2img_scheduler,
        ui_txt2img_width,
        ui_img2img_width,
        ui_txt2img_height,
        ui_img2img_height,
        ui_txt2img_cfg,
        ui_txt2img_hr_cfg,
        ui_img2img_cfg,
        ui_txt2img_distilled_cfg,
        ui_txt2img_hr_distilled_cfg,
        ui_img2img_distilled_cfg,
        ui_txt2img_batch_size,
        ui_img2img_batch_size,
    ]

    ui_forge_preset.change(on_preset_change, inputs=[ui_forge_preset], outputs=output_targets, queue=False, show_progress=False).success(
        fn=_load_presets,
        inputs=[ui_checkpoint, ui_vae, ui_forge_unet_dtype, ui_forge_preset],
        queue=False,
        show_progress=False,
    ).then(js="clickLoraRefresh", fn=None, queue=False, show_progress=False)
    Context.root_block.load(on_preset_change, inputs=[ui_forge_preset], outputs=output_targets, queue=False, show_progress=False)

    refresh_model_loading_parameters()


def _load_presets(ui_checkpoint: str, ui_vae: list[str], ui_forge_unet_dtype: str, ui_forge_preset: str):
    dtype_change(ui_forge_unet_dtype, ui_forge_preset, save=False, refresh=False)
    modules_change(ui_vae, ui_forge_preset, save=False, refresh=False)
    checkpoint_change(ui_checkpoint, ui_forge_preset, save=True, refresh=True)


def on_preset_change(preset: str):
    assert preset is not None
    shared.opts.set("forge_preset", preset)
    shared.opts.save(shared.config_filename)

    if use_shift(preset):
        d_args = {"visible": getattr(shared.opts, f"{preset}_show_shift", True), "label": "Shift"}
    elif use_distill(preset):
        d_args = {"visible": True, "label": "Distilled CFG Scale"}
    else:
        d_args = {"visible": False}

    if (fps := is_video(preset)) > 1:
        batch_args_t2i = {"minimum": 1, "maximum": fps * 15 + 1, "step": fps, "label": "Frames", "value": getattr(shared.opts, f"{preset}_t2i_batch_size", 1)}
    else:
        batch_args_t2i = {"minimum": 1, "maximum": 8, "step": 1, "label": "Batch Size", "value": getattr(shared.opts, f"{preset}_t2i_batch_size", 1)}

    batch_args_i2i = batch_args_t2i.copy()
    batch_args_i2i["value"] = getattr(shared.opts, f"{preset}_i2i_batch_size", 1)

    return [
        # ui_checkpoint, ui_vae, ui_forge_unet_dtype
        gr.update(value=getattr(shared.opts, f"forge_checkpoint_{preset}", shared.opts.sd_model_checkpoint)),
        gr.update(value=[os.path.basename(m) for m in (getattr(shared.opts, f"forge_additional_modules_{preset}", None) or getattr(shared.opts, "forge_additional_modules", []))]),
        gr.update(value=getattr(shared.opts, f"forge_unet_storage_dtype_{preset}", "Automatic")),
        # ui_txt2img_steps, ui_txt2img_hr_steps, ui_img2img_steps
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_step", 20)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_hr_step", 20)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_i2i_step", 20)) > 0 else gr.skip(),
        # ui_txt2img_sampler, ui_img2img_sampler, ui_txt2img_scheduler, ui_img2img_scheduler
        gr.update(value=getattr(shared.opts, f"{preset}_t2i_sampler", "Euler")),
        gr.update(value=getattr(shared.opts, f"{preset}_i2i_sampler", "Euler")),
        gr.update(value=getattr(shared.opts, f"{preset}_t2i_scheduler", "Simple")),
        gr.update(value=getattr(shared.opts, f"{preset}_i2i_scheduler", "Simple")),
        # ui_txt2img_width, ui_img2img_width, ui_txt2img_height, ui_img2img_height
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_width", 1024)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_i2i_width", 1024)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_height", 1024)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_i2i_height", 1024)) > 0 else gr.skip(),
        # ui_txt2img_cfg, ui_txt2img_hr_cfg, ui_img2img_cfg
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_cfg", 1.0)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_t2i_hr_cfg", 1.0)) > 0 else gr.skip(),
        gr.update(value=v) if (v := getattr(shared.opts, f"{preset}_i2i_cfg", 1.0)) > 0 else gr.skip(),
        # ui_txt2img_distilled_cfg, ui_img2img_distilled_cfg, ui_txt2img_hr_distilled_cfg
        gr.update(value=getattr(shared.opts, f"{preset}_t2i_dcfg", 3.0), **d_args),
        gr.update(value=getattr(shared.opts, f"{preset}_t2i_hr_dcfg", 3.0), **d_args),
        gr.update(value=getattr(shared.opts, f"{preset}_i2i_dcfg", 3.0), **d_args),
        # ui_txt2img_batch_size, ui_img2img_batch_size
        gr.update(**batch_args_t2i),
        gr.update(**batch_args_i2i),
    ]
