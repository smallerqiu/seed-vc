# Seed-VC v1 44.1 kHz ONNX models

Converted for ZiCut from the official Seed-VC v1 singing voice conversion checkpoint
(44.1 kHz F0-conditioned DiT + BigVGAN). All graphs use ONNX opset 17 and float32.
The six graphs mirror the PyTorch inference path in `Plachtaa/Seed-VC`.

## Files

| File | Inputs | Outputs |
| --- | --- | --- |
| `whisper_encoder.onnx` | `input_features` float32 `[1, 80, 3000]` (Whisper log-mel, 16 kHz) | `hidden_states` float32 `[1, 1500, 768]` |
| `campplus.onnx` | `fbank` float32 `[1, frames, 80]` (Kaldi fbank, 16 kHz) | `style` float32 `[1, 192]` |
| `rmvpe.onnx` | `mel` float32 `[1, 128, frames]` (frames padded to a multiple of 32) | `salience` float32 `[1, frames, 360]` |
| `length_regulator.onnx` | `semantic` float32 `[1, sem_frames, 768]`, `ylens` int64 `[1]`, `f0` float32 `[1, f0_frames]` | `cond` float32 `[1, mel_frames, 768]` |
| `dit_estimator.onnx` | `x` `[1, 128, T]`, `prompt_x` `[1, 128, T]`, `x_lens` int64 `[1]`, `t` float32 `[1]`, `style` `[1, 192]`, `cond` `[1, T, 768]` | `velocity` float32 `[1, 128, T]` |
| `bigvgan_44k.onnx` | `mel` float32 `[1, 128, frames]` | `audio` float32 `[1, 1, frames * 512]` |

Sampling rate is 44.1 kHz with hop size 512. `T` (mel frames) is dynamic in the DiT,
length regulator and vocoder graphs; the Whisper encoder takes a fixed 30-second
log-mel window. The DiT graph expects the transformer KV/rotary caches to be
stateless at inference, matching Seed-VC's non-causal CFM Euler loop.

## Usage notes

- Feed the source and reference vocal mono at 44.1 kHz; reference clips are usually
  truncated to 25 seconds.
- Run CFM Euler sampling for `diffusion_steps` steps (default 30, ZiCut uses 25)
  with `cfg_rate` 0.7; the output mel is decoded by `bigvgan_44k.onnx`.
- `f0` is in Hz; silence frames are represented by a small floor value.

## Source and license

- [Plachtaa/Seed-VC](https://github.com/Plachtaa/Seed-VC) (GPL-3.0), checkpoint
  `Plachta/Seed-VC/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth`,
  config `config_dit_mel_seed_uvit_whisper_base_f0_44k.yml`.
- Whisper encoder from `openai/whisper-small` (MIT).
- CAMPPlus from `funasr/campplus` (Apache-2.0 / FunASR license).
- RMVPE from `lj1995/VoiceConversionWebUI` (MIT).
- BigVGAN vocoder from `nvidia/bigvgan_v2_44khz_128band_512x` (NVIDIA BigVGAN license).

See `LICENSE` in this directory for the Seed-VC GPL-3.0 license text.
