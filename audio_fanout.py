# -*- coding: utf-8 -*-
import math
import torch


def _ensure_batch(waveform: torch.Tensor) -> torch.Tensor:
    # Expected shape: [B, C, T]. If [C, T], add batch dim.
    if waveform.ndim == 2:
        return waveform.unsqueeze(0)
    return waveform


def _split_equal(waveform: torch.Tensor, segments: int, pad_mode: str):
    waveform = _ensure_batch(waveform)
    b, c, t = waveform.shape
    if t <= 0:
        raise ValueError("音频为空，无法分段。")

    n = max(1, int(segments))
    seg_len = int(math.ceil(float(t) / float(n)))
    seg_len = max(1, seg_len)

    segs = []
    for i in range(n):
        start = int(i * seg_len)
        end = int(min(start + seg_len, t))
        seg = waveform[..., start:end]
        cur = int(end - start)
        if cur < seg_len:
            pad_len = int(seg_len - cur)
            if pad_mode == "尾部复制" and cur > 0:
                pad = seg[..., -1:].repeat(1, 1, pad_len)
            else:
                pad = torch.zeros((seg.shape[0], seg.shape[1], pad_len), dtype=seg.dtype, device=seg.device)
            seg = torch.cat([seg, pad], dim=-1)
        segs.append(seg)

    return segs, seg_len


def _silence_like(waveform: torch.Tensor, seg_len: int):
    b, c, _ = waveform.shape
    return torch.zeros((b, c, seg_len), dtype=waveform.dtype, device=waveform.device)


def _clone_last(last_seg: torch.Tensor, seg_len: int):
    cur = last_seg.shape[-1]
    if cur == seg_len:
        return last_seg.clone()
    if cur <= 0:
        return torch.zeros((last_seg.shape[0], last_seg.shape[1], seg_len), dtype=last_seg.dtype, device=last_seg.device)
    pad_len = seg_len - cur
    pad = last_seg[..., -1:].repeat(1, 1, pad_len)
    return torch.cat([last_seg, pad], dim=-1)


class NBAudioSegmentFanOut8:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "音频": ("AUDIO",),
                "分段数": ("INT", {"default": 2, "min": 1, "max": 1024, "step": 1}),
                "补齐方式": (["零填充", "尾部复制"],),
                "不足处理": (["静音段", "复制最后一段"],),
                "启用调试输出": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = (
        "AUDIO", "AUDIO", "AUDIO", "AUDIO",
        "AUDIO", "AUDIO", "AUDIO", "AUDIO",
        "INT", "FLOAT", "STRING",
    )
    RETURN_NAMES = (
        "段1", "段2", "段3", "段4",
        "段5", "段6", "段7", "段8",
        "每段采样点数", "每段时长_秒", "调试信息",
    )
    FUNCTION = "run"
    CATEGORY = "NBtk/音频"

    def run(self, 音频, 分段数, 补齐方式, 不足处理, 启用调试输出):
        waveform = _ensure_batch(音频["waveform"])
        sample_rate = int(音频["sample_rate"])

        debug = []
        if waveform.shape[0] > 1:
            debug.append(f"输入批次为 {waveform.shape[0]}，默认只使用第1条音频。")
            waveform = waveform[:1]

        pad_mode = "尾部复制" if 补齐方式 == "尾部复制" else "零填充"
        segs, seg_len = _split_equal(waveform, 分段数, pad_mode)

        if len(segs) > 8:
            debug.append(f"分段数={len(segs)} 超过8，只输出前8段。")
            segs = segs[:8]

        # fill to 8
        if len(segs) < 8:
            if 不足处理 == "复制最后一段" and len(segs) > 0:
                last = segs[-1]
                while len(segs) < 8:
                    segs.append(_clone_last(last, seg_len))
            else:
                silence = _silence_like(waveform, seg_len)
                while len(segs) < 8:
                    segs.append(silence.clone())

        seg_seconds = float(seg_len) / float(sample_rate)
        if 启用调试输出:
            total_samples = int(waveform.shape[-1])
            total_seconds = float(total_samples) / float(sample_rate)
            debug.append(f"原始总采样点: {total_samples}")
            debug.append(f"原始时长: {total_seconds:.3f} 秒")
            debug.append(f"分段数: {int(分段数)}")
            debug.append(f"每段采样点: {seg_len}")
            debug.append(f"每段时长: {seg_seconds:.3f} 秒")

        out = [
            {"waveform": segs[i], "sample_rate": sample_rate}
            for i in range(8)
        ]
        return (*out, int(seg_len), float(seg_seconds), "\n".join(debug))


NODE_CLASS_MAPPINGS = {
    "NBAudioSegmentFanOut8": NBAudioSegmentFanOut8,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NBAudioSegmentFanOut8": "NBtk音频分段扇出(8路)",
}
