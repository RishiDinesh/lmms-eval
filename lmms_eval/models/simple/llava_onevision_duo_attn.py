from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import PIL
import torch
from decord import VideoReader, cpu
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.duo_attention_eval import compute_video_sampling_plan, probe_video_metadata, resolve_attention_dir
from lmms_eval.models.model_utils.load_video import read_video
from lmms_eval.models.simple.llava_hf import DEFAULT_IMAGE_TOKEN, DEFAULT_VIDEO_TOKEN, LlavaHf, VICUNA_CHAT_TEMPLATE, eval_logger


@dataclass(frozen=True)
class LoadedVideo:
    frames: np.ndarray
    path: str
    duration_seconds: float
    sampled_frame_count: int
    actual_fps: Optional[float]
    total_frames: int


def import_duo_attention_tools():
    try:
        patch_module = importlib.import_module("duo_attn.patch")
        utils_module = importlib.import_module("duo_attn.utils")
    except ImportError as exc:
        raise ImportError(
            "DuoAttention evaluation requires the local `duo_attn` package and its runtime dependencies. "
            "Run from the repo root or add the repo root to `PYTHONPATH` before launching lmms-eval."
        ) from exc

    return (
        patch_module.enable_duo_attention_eval,
        utils_module.load_attn_pattern,
        utils_module.sparsify_attention_heads,
    )


def _normalize_optional_float(value: Optional[Union[str, float]]) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"", "none", "null"}:
            return None
        return float(normalized)
    return float(value)


def _normalize_bool(value: Union[str, bool, int, None]) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _resolve_video_path(video_path: Union[str, tuple, list]) -> str:
    if isinstance(video_path, str):
        return video_path
    if isinstance(video_path, (tuple, list)) and len(video_path) > 0 and isinstance(video_path[0], str):
        return video_path[0]
    raise TypeError(f"Unsupported video path type: {type(video_path).__name__}")


def _checkpoint_slug(model_name: Optional[str]) -> Optional[str]:
    if model_name is None:
        return None
    normalized = model_name.strip().rstrip("/")
    if not normalized:
        return None
    return normalized.split("/")[-1]


def _build_llava_video_inputs_embeds(
    model,
    model_inputs: dict[str, torch.Tensor],
) -> torch.Tensor:
    input_embed_layer = model.get_input_embeddings()
    input_ids = model_inputs["input_ids"].to(input_embed_layer.weight.device)
    inputs_embeds = input_embed_layer(input_ids)

    pixel_values_videos = model_inputs.get("pixel_values_videos", None)
    if pixel_values_videos is None:
        return inputs_embeds

    vision_dtype = next(model.vision_tower.parameters()).dtype
    vision_device = next(model.vision_tower.parameters()).device
    pixel_values_videos = pixel_values_videos.to(
        device=vision_device,
        dtype=vision_dtype,
    )
    batch_size, frames, channels, height, width = pixel_values_videos.shape
    pixel_values_videos = pixel_values_videos.view(
        batch_size * frames,
        channels,
        height,
        width,
    )

    vision_feature_layer = model.config.vision_feature_layer
    vision_feature_select_strategy = model.config.vision_feature_select_strategy

    if vision_feature_layer == -1:
        video_features = model.vision_tower(
            pixel_values_videos,
            output_hidden_states=False,
        )
        selected_video_feature = video_features.last_hidden_state
    else:
        video_features = model.vision_tower(
            pixel_values_videos,
            output_hidden_states=True,
        )
        selected_video_feature = video_features.hidden_states[vision_feature_layer]

    if vision_feature_select_strategy == "default":
        selected_video_feature = selected_video_feature[:, 1:]
    elif vision_feature_select_strategy != "full":
        raise ValueError(
            "Unexpected vision_feature_select_strategy="
            f"{vision_feature_select_strategy}"
        )

    video_features = model.multi_modal_projector(selected_video_feature)
    video_features = model.apply_pooling(video_features)
    video_features = video_features.reshape(
        batch_size,
        frames * video_features.shape[1],
        -1,
    )
    image_newline = model.image_newline[None, None, :].repeat(batch_size, 1, 1).to(
        video_features.device
    )
    video_features = torch.cat((video_features, image_newline), dim=1)
    video_features = video_features.flatten(0, 1)

    special_video_mask = (
        (input_ids == model.config.video_token_index)
        .unsqueeze(-1)
        .expand_as(inputs_embeds)
        .to(inputs_embeds.device)
    )
    video_features = video_features.to(inputs_embeds.device, inputs_embeds.dtype)
    inputs_embeds = inputs_embeds.masked_scatter(special_video_mask, video_features)
    return inputs_embeds


@register_model("llava_onevision_duo_attn")
class LlavaOnevisionDuoAttn(LlavaHf):
    def __init__(
        self,
        pretrained: str = "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        revision: str = "main",
        device: str = "cuda",
        dtype: Optional[Union[str, torch.dtype]] = "auto",
        batch_size: int = 1,
        trust_remote_code: Optional[bool] = False,
        attn_implementation: Optional[str] = None,
        device_map: str = "",
        chat_template: Optional[str] = None,
        use_cache: bool = True,
        max_frames_num: Optional[int] = 32,
        attn_dir: Optional[str] = None,
        attn_load_dir: Optional[str] = None,
        sparsity: Optional[float] = 0.5,
        threshold: Optional[float] = 0.5,
        deploy_sink_size: Optional[Union[str, int]] = None,
        deploy_recent_size: Optional[Union[str, int]] = None,
        fps: Optional[Union[str, float]] = None,
        cap_fps_sampling: Union[str, bool, int, None] = False,
        video_decode_backend: str = "decord",
        decoding_simulation_length: Union[str, int, None] = 0,
        **kwargs,
    ) -> None:
        self.attn_dir = resolve_attention_dir(attn_dir, attn_load_dir)
        self.duo_attention_enabled = self.attn_dir is not None
        self.sparsity = _normalize_optional_float(sparsity)
        self.threshold = _normalize_optional_float(threshold)
        self.deploy_sink_size = (
            None if deploy_sink_size is None else int(deploy_sink_size)
        )
        self.deploy_recent_size = (
            None if deploy_recent_size is None else int(deploy_recent_size)
        )
        self.fps = fps
        self.cap_fps_sampling = _normalize_bool(cap_fps_sampling)
        self.video_decode_backend = video_decode_backend.strip().lower()
        self.decoding_simulation_length = max(
            0,
            int(decoding_simulation_length or 0),
        )
        if self.duo_attention_enabled:
            attn_implementation = "eager"

        super().__init__(
            pretrained=pretrained,
            revision=revision,
            device=device,
            dtype=dtype,
            batch_size=batch_size,
            trust_remote_code=trust_remote_code,
            attn_implementation=attn_implementation,
            device_map=device_map,
            chat_template=chat_template,
            use_cache=use_cache,
            max_frames_num=max_frames_num,
            **kwargs,
        )

        if self.duo_attention_enabled:
            self._enable_duo_attention()
        else:
            eval_logger.info("Running llava_onevision_duo_attn in baseline mode without DuoAttention.")

    def _enable_duo_attention(self) -> None:
        enable_duo_attention_eval, load_attn_pattern, sparsify_attention_heads = import_duo_attention_tools()

        full_attention_heads, sink_size, recent_size = load_attn_pattern(str(self.attn_dir))
        if self.deploy_sink_size is not None:
            sink_size = self.deploy_sink_size
        if self.deploy_recent_size is not None:
            recent_size = self.deploy_recent_size
        self._validate_duo_attention_pattern(full_attention_heads)
        full_attention_heads, actual_sparsity = sparsify_attention_heads(
            full_attention_heads,
            threshold=self.threshold,
            sparsity=self.sparsity,
        )
        self.actual_sparsity = actual_sparsity
        eval_logger.info(
            f"Loaded DuoAttention pattern from {self.attn_dir} with sink_size={sink_size}, "
            f"recent_size={recent_size}, sparsity={actual_sparsity:.4f}"
        )
        enable_duo_attention_eval(
            self.model,
            full_attention_heads,
            sink_size,
            recent_size,
        )

    def _validate_duo_attention_pattern(self, full_attention_heads) -> None:
        qwen2_layers = self.model.language_model.model.layers
        expected_num_layers = len(qwen2_layers)
        actual_num_layers = int(len(full_attention_heads))
        if actual_num_layers != expected_num_layers:
            raise ValueError(
                "DuoAttention pattern is incompatible with the loaded checkpoint: "
                f"pattern has {actual_num_layers} layers but the model expects {expected_num_layers}. "
                f"checkpoint={self.pretrained}, attn_dir={self.attn_dir}"
            )

        expected_num_kv_heads = int(qwen2_layers[0].self_attn.num_key_value_heads)
        actual_num_kv_heads = int(np.asarray(full_attention_heads).shape[-1])
        if actual_num_kv_heads != expected_num_kv_heads:
            config_path = Path(self.attn_dir) / "config.json"
            trained_model_name = None
            if config_path.is_file():
                with config_path.open("r", encoding="utf-8") as f:
                    trained_model_name = json.load(f).get("model_name")

            mismatch_hint = ""
            pretrained_slug = _checkpoint_slug(self.pretrained)
            trained_slug = _checkpoint_slug(trained_model_name)
            if trained_slug is not None and pretrained_slug is not None and trained_slug != pretrained_slug:
                mismatch_hint = f" The attention pattern was trained for {trained_model_name}, not {self.pretrained}."

            raise ValueError(
                "DuoAttention pattern is incompatible with the loaded checkpoint: "
                f"pattern has {actual_num_kv_heads} KV heads per layer but the model expects {expected_num_kv_heads}. "
                f"checkpoint={self.pretrained}, attn_dir={self.attn_dir}.{mismatch_hint}"
            )

    def load_video(self, video_path, max_frames_num):
        return self.load_video_with_metadata(video_path, max_frames_num).frames

    def load_video_with_metadata(self, video_path, max_frames_num) -> LoadedVideo:
        resolved_path = _resolve_video_path(video_path)

        if self.video_decode_backend == "decord":
            vr = VideoReader(resolved_path, ctx=cpu(0))
            total_frame_num = len(vr)
            video_fps = float(vr.get_avg_fps())
            if video_fps <= 0:
                raise ValueError(f"Could not determine FPS for video: {resolved_path}")
            video_duration = total_frame_num / video_fps
            plan = compute_video_sampling_plan(
                total_frames=total_frame_num,
                duration_seconds=video_duration,
                fps=self.fps,
                max_frames_num=max_frames_num,
                cap_fps_sampling=self.cap_fps_sampling,
            )
            frame_idx = np.linspace(0, total_frame_num - 1, plan.target_frames, dtype=int).tolist()
            spare_frames = vr.get_batch(frame_idx).asnumpy()
            return LoadedVideo(
                frames=spare_frames,
                path=resolved_path,
                duration_seconds=plan.duration_seconds,
                sampled_frame_count=int(spare_frames.shape[0]),
                actual_fps=plan.actual_fps,
                total_frames=total_frame_num,
            )

        total_frame_num, video_duration = probe_video_metadata(resolved_path)
        plan = compute_video_sampling_plan(
            total_frames=total_frame_num,
            duration_seconds=video_duration,
            fps=self.fps,
            max_frames_num=max_frames_num,
            cap_fps_sampling=self.cap_fps_sampling,
        )
        spare_frames = read_video(
            resolved_path,
            num_frm=plan.target_frames,
            fps=None,
            backend=self.video_decode_backend,
        )
        return LoadedVideo(
            frames=spare_frames,
            path=resolved_path,
            duration_seconds=plan.duration_seconds,
            sampled_frame_count=int(spare_frames.shape[0]),
            actual_fps=plan.actual_fps,
            total_frames=total_frame_num,
        )

    def _format_video_error(self, loaded_video: LoadedVideo, prompt_length: Optional[int], exc: Exception) -> str:
        prompt_length_str = "unknown" if prompt_length is None else str(prompt_length)
        return (
            "Video evaluation failed for "
            f"{loaded_video.path}. duration_seconds={loaded_video.duration_seconds:.2f}, "
            f"sampled_frame_count={loaded_video.sampled_frame_count}, "
            f"prompt_length={prompt_length_str}, backend={self.video_decode_backend}, "
            f"fps={self.fps}, actual_fps={loaded_video.actual_fps}. Original error: {exc}"
        )

    def _generate_video_with_simulated_tail(
        self,
        inputs: dict[str, torch.Tensor],
        max_new_tokens: int,
    ) -> Optional[torch.Tensor]:
        if max_new_tokens <= 0 or self.decoding_simulation_length <= 0:
            return None

        input_ids = inputs["input_ids"]
        total_prompt_len = int(input_ids.shape[-1])
        if total_prompt_len <= 1:
            return None

        video_token_positions = torch.nonzero(
            input_ids[0] == self.model.config.video_token_index,
            as_tuple=False,
        )
        min_prefix_len = 1
        if video_token_positions.numel() > 0:
            min_prefix_len = max(
                min_prefix_len,
                int(video_token_positions[-1].item()) + 1,
            )

        max_simulatable_tail = total_prompt_len - min_prefix_len
        if max_simulatable_tail <= 0:
            return None

        simulation_length = min(
            self.decoding_simulation_length,
            max_simulatable_tail,
        )
        simulation_start_idx = total_prompt_len - simulation_length

        prefix_inputs = dict(inputs)
        prefix_inputs["input_ids"] = input_ids[:, :simulation_start_idx]
        if "attention_mask" in inputs:
            prefix_inputs["attention_mask"] = inputs["attention_mask"][
                :, :simulation_start_idx
            ]

        language_model = self.model.language_model
        eos_token_id = self.eot_token_id

        with torch.inference_mode():
            prefix_inputs_embeds = _build_llava_video_inputs_embeds(self.model, prefix_inputs)
            outputs = language_model(
                inputs_embeds=prefix_inputs_embeds,
                past_key_values=None,
                use_cache=self.use_cache,
                num_logits_to_keep=1,
            )
            past_key_values = outputs.past_key_values

            for input_id in input_ids[0, simulation_start_idx:]:
                outputs = language_model(
                    input_ids=input_id.view(1, 1),
                    past_key_values=past_key_values,
                    use_cache=self.use_cache,
                    num_logits_to_keep=1,
                )
                past_key_values = outputs.past_key_values

            pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
            generated_content = [pred_token_idx]

            if pred_token_idx.item() == eos_token_id:
                return torch.cat(generated_content, dim=1)

            for _ in range(max_new_tokens - 1):
                outputs = language_model(
                    input_ids=pred_token_idx,
                    past_key_values=past_key_values,
                    use_cache=self.use_cache,
                    num_logits_to_keep=1,
                )
                past_key_values = outputs.past_key_values
                pred_token_idx = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
                generated_content.append(pred_token_idx)
                if pred_token_idx.item() == eos_token_id:
                    break

        return torch.cat(generated_content, dim=1)

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tok_encode(x[0])
            return -len(toks), x[0]

        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        num_iters = len(requests) // self.batch_size if len(requests) % self.batch_size == 0 else len(requests) // self.batch_size + 1
        pbar = tqdm(total=num_iters, disable=(self.rank != 0), desc="Model Responding")
        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            task_name = task[0]
            split_name = split[0]
            visuals = [doc_to_visual[0](self.task_dict[task_name][split_name][ids]) for ids in doc_id]
            visuals = self.flatten(visuals)
            if len(visuals) == 0:
                task_type = "text"
            elif isinstance(visuals[0], PIL.Image.Image):
                task_type = "image"
            elif isinstance(visuals[0], str):
                task_type = "video"
            else:
                raise TypeError(f"Unsupported visual type: {type(visuals[0]).__name__}")

            gen_kwargs = dict(all_gen_kwargs[0])
            if "until" in gen_kwargs:
                until = gen_kwargs.pop("until")
                if isinstance(until, str):
                    until = [until]
                elif not isinstance(until, list):
                    raise ValueError(f"Expected `gen_kwargs['until']` to be Union[str, list], got {type(until)}")

            assert self.batch_size_per_gpu == 1, "Do not support batch_size_per_gpu > 1 for now"
            context = contexts[0]

            if DEFAULT_IMAGE_TOKEN not in context and DEFAULT_VIDEO_TOKEN not in context:
                if task_type == "image":
                    image_tokens = [DEFAULT_IMAGE_TOKEN] * len(visuals)
                elif task_type == "video":
                    image_tokens = [DEFAULT_VIDEO_TOKEN] * len(visuals)
                else:
                    image_tokens = []
                if image_tokens:
                    context = f"{' '.join(image_tokens)}\n{context}"

            messages = [{"role": "user", "content": context}]
            if self.chat_template is not None:
                self.tokenizer.chat_template = self.chat_template
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            elif self.tokenizer.chat_template is not None:
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            else:
                self.tokenizer.chat_template = VICUNA_CHAT_TEMPLATE
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            if self.accelerator.is_main_process and doc_id[0] % 100 == 0:
                eval_logger.debug(f"Prompt for doc ID {doc_id[0]}:\n\n{text}\n")

            loaded_video = None
            prompt_length = None
            if task_type == "video":
                loaded_video = self.load_video_with_metadata(visuals, self.max_frames_num)
                visuals = [loaded_video.frames]

            try:
                if task_type == "image":
                    inputs = self._image_processor(images=visuals, text=text, return_tensors="pt").to(self._device, self.model.dtype)
                elif task_type == "video":
                    inputs = self._image_processor(videos=visuals, text=text, return_tensors="pt").to(self._device, self.model.dtype)
                else:
                    inputs = self._image_processor(text=text, return_tensors="pt").to(self._device, self.model.dtype)
                prompt_length = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else None
            except Exception as exc:
                if loaded_video is not None:
                    raise RuntimeError(self._format_video_error(loaded_video, prompt_length, exc)) from exc
                raise

            if "max_new_tokens" not in gen_kwargs:
                gen_kwargs["max_new_tokens"] = 1024
            if "temperature" not in gen_kwargs:
                gen_kwargs["temperature"] = 0
            if "top_p" not in gen_kwargs:
                gen_kwargs["top_p"] = None
            if "num_beams" not in gen_kwargs:
                gen_kwargs["num_beams"] = 1
            do_sample = gen_kwargs["temperature"] > 0

            cont = None

            try:
                if (
                    task_type == "video"
                    and self.decoding_simulation_length > 0
                    and not do_sample
                    and gen_kwargs["num_beams"] == 1
                ):
                    cont = self._generate_video_with_simulated_tail(
                        inputs=inputs,
                        max_new_tokens=gen_kwargs["max_new_tokens"],
                    )

                if cont is None:
                    cont = self.model.generate(
                        **inputs,
                        do_sample=do_sample,
                        temperature=gen_kwargs["temperature"] if do_sample else None,
                        top_p=gen_kwargs["top_p"],
                        num_beams=gen_kwargs["num_beams"],
                        max_new_tokens=gen_kwargs["max_new_tokens"],
                        use_cache=self.use_cache,
                        pad_token_id=self.eot_token_id,
                        eos_token_id=self.eot_token_id,
                    )
                    cont = cont[:, inputs["input_ids"].shape[-1] :]
            except Exception as exc:
                if loaded_video is not None:
                    raise RuntimeError(self._format_video_error(loaded_video, prompt_length, exc)) from exc
                eval_logger.error(f"Error {exc} in generating")
                cont = ""

            if isinstance(cont, str):
                text_outputs = cont
            else:
                text_outputs = self.tokenizer.batch_decode(cont, skip_special_tokens=True)[0]
            if self.accelerator.is_main_process and doc_id[0] % 100 == 0:
                eval_logger.debug(f"Generated text for doc ID {doc_id[0]}:\n\n{text_outputs}\n")

            res.append(text_outputs)
            self.cache_hook.add_partial("generate_until", (context, gen_kwargs), text_outputs)
            pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res
