#!/usr/bin/env python3
"""Export Seed-VC v1 (44.1 kHz F0 singing model) submodels to ONNX for ZiCut."""
import argparse
import os
import sys
import torch
import torch.nn as nn
import yaml
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from inference import load_models  # noqa: E402


class WhisperEncoderWrapper(nn.Module):
    def __init__(self, whisper_model):
        super().__init__()
        self.encoder = whisper_model.encoder if hasattr(whisper_model, "encoder") else whisper_model.model.encoder

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_features).last_hidden_state


class LengthRegulatorWrapper(nn.Module):
    def __init__(self, lr):
        super().__init__()
        self.lr = lr

    def forward(self, x: torch.Tensor, ylens: torch.Tensor, f0: torch.Tensor) -> torch.Tensor:
        cond, _, _, _, _ = self.lr(x, ylens=ylens, n_quantizers=3, f0=f0)
        return cond


class DiTWrapper(nn.Module):
    def __init__(self, estimator):
        super().__init__()
        self.estimator = estimator

    def forward(
        self,
        x: torch.Tensor,
        prompt_x: torch.Tensor,
        x_lens: torch.Tensor,
        t: torch.Tensor,
        style: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        return self.estimator(x, prompt_x, x_lens, t, style, cond)


def export_onnx(output_dir: str, opset: int = 17):
    os.makedirs(output_dir, exist_ok=True)
    args = SimpleNamespace(
        f0_condition=True,
        checkpoint=None,
        config=None,
        fp16=False,
    )
    model, _, _, vocoder_fn, campplus_model, _, _ = load_models(args)
    for key in model:
        model[key] = model[key].float().eval().cpu()
    estimator_transformer = model.cfm.estimator.transformer
    estimator_transformer.max_seq_length = -1
    estimator_transformer.max_batch_size = -1
    model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)
    campplus_model = campplus_model.float().eval().cpu()
    vocoder_fn = vocoder_fn.float().eval().cpu()

    # 1. Whisper encoder (16kHz -> 80x3000 mel -> [1, 1500, 768])
    from transformers import AutoModelForSpeechSeq2Seq
    cfg = yaml.safe_load(open("configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml", "r"))
    whisper_name = cfg["model_params"]["speech_tokenizer"]["name"]
    whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(whisper_name).float().eval().cpu()
    whisper_wrap = WhisperEncoderWrapper(whisper_model).eval()
    dummy_mel_16k = torch.randn(1, 80, 3000, dtype=torch.float32)
    torch.onnx.export(
        whisper_wrap,
        (dummy_mel_16k,),
        os.path.join(output_dir, "whisper_encoder.onnx"),
        input_names=["input_features"],
        output_names=["hidden_states"],
        opset_version=opset,
    )

    # 2. CAMPPlus style encoder ([1, T_fbank, 80] -> [1, 192])
    dummy_fbank = torch.randn(1, 300, 80, dtype=torch.float32)
    torch.onnx.export(
        campplus_model,
        (dummy_fbank,),
        os.path.join(output_dir, "campplus.onnx"),
        input_names=["fbank"],
        output_names=["style"],
        dynamic_axes={"fbank": {1: "frames"}},
        opset_version=opset,
    )

    # 3. RMVPE F0 mel-to-salience ([1, 128, T] -> [1, T, 360])
    from modules.rmvpe import RMVPE
    from hf_utils import load_custom_model_from_hf
    rmvpe_path = load_custom_model_from_hf("lj1995/VoiceConversionWebUI", "rmvpe.pt", None)
    rmvpe = RMVPE(rmvpe_path, is_half=False, device="cpu")
    rmvpe_net = rmvpe.model.float().eval().cpu()
    dummy_rmvpe_mel = torch.randn(1, 128, 320, dtype=torch.float32)
    torch.onnx.export(
        rmvpe_net,
        (dummy_rmvpe_mel,),
        os.path.join(output_dir, "rmvpe.onnx"),
        input_names=["mel"],
        output_names=["salience"],
        dynamic_axes={"mel": {2: "frames"}, "salience": {1: "frames"}},
        opset_version=opset,
    )

    # 4. Length regulator ([1, T_sem, 768], [1], [1, T_f0] -> [1, T_mel, 768])
    lr_wrap = LengthRegulatorWrapper(model.length_regulator).eval()
    dummy_sem = torch.randn(1, 200, 768, dtype=torch.float32)
    dummy_ylen = torch.tensor([345], dtype=torch.long)
    dummy_f0 = torch.full((1, 400), 220.0, dtype=torch.float32)
    torch.onnx.export(
        lr_wrap,
        (dummy_sem, dummy_ylen, dummy_f0),
        os.path.join(output_dir, "length_regulator.onnx"),
        input_names=["semantic", "ylens", "f0"],
        output_names=["cond"],
        dynamic_axes={
            "semantic": {1: "sem_frames"},
            "f0": {1: "f0_frames"},
            "cond": {1: "mel_frames"},
        },
        opset_version=opset,
    )

    # 5. DiT CFM estimator
    estimator = model.cfm.estimator
    for name in ("style_as_token", "time_as_token"):
        setattr(estimator, name, int(getattr(estimator, name)))
    dit_wrap = DiTWrapper(estimator).eval()
    t_mel = 400
    dummy_x = torch.randn(1, 128, t_mel, dtype=torch.float32)
    dummy_prompt = torch.randn(1, 128, t_mel, dtype=torch.float32)
    dummy_xlens = torch.tensor([t_mel], dtype=torch.long)
    dummy_t = torch.tensor([0.5], dtype=torch.float32)
    dummy_style = torch.randn(1, 192, dtype=torch.float32)
    dummy_cond = torch.randn(1, t_mel, 768, dtype=torch.float32)
    torch.onnx.export(
        dit_wrap,
        (dummy_x, dummy_prompt, dummy_xlens, dummy_t, dummy_style, dummy_cond),
        os.path.join(output_dir, "dit_estimator.onnx"),
        input_names=["x", "prompt_x", "x_lens", "t", "style", "cond"],
        output_names=["velocity"],
        dynamic_axes={
            "x": {2: "frames"},
            "prompt_x": {2: "frames"},
            "cond": {1: "frames"},
            "velocity": {2: "frames"},
        },
        opset_version=opset,
    )

    # 6. BigVGAN 44.1kHz vocoder ([1, 128, T] -> [1, 1, T * 512])
    # Dynamic channel expansion of the anti-aliasing filter makes the conv kernel
    # shape unknown to the ONNX exporter; cache the expanded filter per module on
    # an eager pass so the traced graph sees a constant weight.
    from torch.nn import functional as F
    from modules.bigvgan.alias_free_activation.torch.resample import UpSample1d
    from modules.bigvgan.alias_free_activation.torch.filter import LowPassFilter1d

    def cached_filter(module, channels):
        weight = getattr(module, "_onnx_filter", None)
        if weight is None:
            weight = module.filter.expand(channels, -1, -1).contiguous()
            module._onnx_filter = weight
        return weight

    def up_sample_export(self, x):
        weight = cached_filter(self, x.shape[1])
        x = F.pad(x, (self.pad, self.pad), mode="replicate")
        x = self.ratio * F.conv_transpose1d(x, weight, stride=self.stride, groups=weight.shape[0])
        x = x[..., self.pad_left : -self.pad_right]
        return x

    def low_pass_export(self, x):
        weight = cached_filter(self, x.shape[1])
        if self.padding:
            x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        return F.conv1d(x, weight, stride=self.stride, groups=weight.shape[0])

    UpSample1d.forward = up_sample_export
    LowPassFilter1d.forward = low_pass_export
    with torch.no_grad():
        vocoder_fn(torch.randn(1, 128, 32, dtype=torch.float32))
    dummy_voc_mel = torch.randn(1, 128, 128, dtype=torch.float32)
    torch.onnx.export(
        vocoder_fn,
        (dummy_voc_mel,),
        os.path.join(output_dir, "bigvgan_44k.onnx"),
        input_names=["mel"],
        output_names=["audio"],
        dynamic_axes={"mel": {2: "frames"}, "audio": {2: "samples"}},
        opset_version=opset,
    )
    print(f"Exported all 6 Seed-VC v1 44k ONNX models to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="./onnx_v1_44k", help="Output directory for ONNX models")
    parser.add_argument("--opset", type=int, default=17)
    cli_args = parser.parse_args()
    export_onnx(cli_args.output, cli_args.opset)
