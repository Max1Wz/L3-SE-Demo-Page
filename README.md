<div align="center">
  <h1>L3-SE: Reducing Linguistic Hallucination in LM-Based Speech Enhancement via Noise-Invariant Acoustic-Semantic Distillation</h1>

  <p>
    <a href="https://github.com/Max1Wz/L3-SE"><img src="https://img.shields.io/badge/GitHub-L3--SE-181717?logo=github&amp;logoColor=white" alt="GitHub repository"></a>
    <a href="https://max1wz.github.io/L3-SE-Demo-Page/"><img src="https://img.shields.io/badge/🌐%20Demo-Page-brightgreen" alt="Audio demo page"></a>
    <a href="https://arxiv.org/abs/2605.08608"><img src="https://img.shields.io/badge/arXiv-2605.08608-blueviolet?logo=arxiv&amp;logoColor=white" alt="arXiv: 2605.08608"></a>
    <a href="https://huggingface.co/MaxWz/L3-SE"><img src="https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?logo=huggingface&amp;logoColor=black" alt="Hugging Face model"></a>
  </p>

  <p>
    Zheng Wang<sup>1</sup>, Xiaobin Rong<sup>1</sup>, Hang Su<sup>2</sup>, Tianyi Tan<sup>1</sup>, Junnan Wu<sup>2</sup>,<br>
    Lichun Fan<sup>2,*</sup>, Zhenbo Luo<sup>2</sup>, Jian Luan<sup>2</sup>, Jing Lu<sup>1,*</sup>
  </p>
  <p>
    <sup>1</sup> Nanjing University, China &nbsp;&nbsp; <sup>2</sup> MiLM Plus, Xiaomi Inc., China<br>
    <sup>*</sup> Corresponding authors
  </p>

  <p>
    <a href="https://github.com/Max1Wz/L3-SE/blob/main/2605.08608v1.pdf">Paper PDF</a> ·
    <a href="#usage">Quick start</a> ·
    <a href="#model">Model</a> ·
    <a href="#highlights">Method</a> ·
    <a href="#results">Results</a> ·
    <a href="#citation">Citation</a> ·
    <a href="https://github.com/Max1Wz/L3-SE/blob/main/README_zh.md">简体中文</a>
  </p>
</div>

<a name="usage"></a>

## 🛠️ Environment Setup

Run the commands on this page from the project root. A CUDA GPU with BF16 support is recommended.

```bash
git clone https://github.com/Max1Wz/L3-SE.git
cd L3-SE
conda create -n l3se python=3.10 -y
conda activate l3se
python -m pip install -r code/requirements.txt
```

If your GPU driver requires a specific PyTorch build, install it before the last command.

<a name="model"></a>

## 🧩 Model Checkpoint

| Model | Hugging Face | Sample rate | Acoustic token rate | Format | Size |
| :---: | :---: | :---: | :---: | :---: | :---: |
| L3-SE | [🤗 MaxWz/L3-SE](https://huggingface.co/MaxWz/L3-SE) | 16 kHz | 100 tokens/s | safetensors | 3.47 GB |

Download the two model files into `weights/l3se/` with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
hf download MaxWz/L3-SE --local-dir weights/l3se
```

```text
weights/l3se/
├── config.json
└── model.safetensors
```

The checkpoint contains the NI-Encoder, acoustic LM and WavCodec decoder. Inference runs offline without separate WavLM or Qwen downloads. File sizes and SHA-256 hashes are listed in the [model notes](https://github.com/Max1Wz/L3-SE/blob/main/weights/README.md).

## 🎧 Inference

```bash
# One recording → outputs/noisy.wav
python -I code/enhance.py noisy.wav outputs

# A flat directory of WAVs, loading the model once
python -I code/enhance.py noisy-folder outputs-folder --device cuda:0
```

The CLI converts each clip to mono 16 kHz and accepts **40 ms to 10 seconds** of audio. It writes PCM-16 WAVs with the same sample count as the resampled input and never overwrites existing files.

To use a model stored elsewhere, append `--model /path/to/l3se` or `--model /path/to/l3se/model.safetensors`, with the matching `config.json` next to the weights. See [CLI options and Python API](https://github.com/Max1Wz/L3-SE/blob/main/code/README.md).

## 🧪 DNS1 synthetic set

The enhanced audio for the 300 DNS1 synthetic utterances is included in [`results/DNS1_synthetic/`](https://github.com/Max1Wz/L3-SE/tree/main/results/DNS1_synthetic). To process the test set yourself, pass the parent directory of `no_reverb/` and `with_reverb/`:

```bash
python -I code/enhance.py /datasets/DNS1/synthetic outputs-dns1 --dns1
```

Both splits share one loaded model. See the [DNS1 notes](https://github.com/Max1Wz/L3-SE/blob/main/results/DNS1_synthetic/README.md) for the file naming and the paper's Table 4 results.

<a name="highlights"></a>

## 🔍 How L3-SE Works

<p align="center">
  <a href="https://github.com/Max1Wz/L3-SE/blob/main/assets/inference.svg"><img src="https://raw.githubusercontent.com/Max1Wz/L3-SE/main/assets/inference.svg" width="100%" alt="NI-Encoder extracts acoustic and semantic features from noisy speech. Qwen3 predicts acoustic tokens. WavCodec decodes enhanced speech."></a>
  <br><em>Inference path, adapted from Figure 1. The two clean-speech teachers are used only during training.</em>
</p>

- **Noise-invariant distillation.** The NI-Encoder learns to predict two sets of clean-speech features from noisy audio. WavCodec provides acoustic targets and WavS2T provides linguistic targets.
- **Acoustic and semantic conditioning.** A ConvNeXt acoustic head and a Transformer semantic head share a WavLM backbone. Their combined features form the prefix for a fine-tuned Qwen3-0.6B acoustic LM.
- **Waveform reconstruction.** The LM predicts acoustic tokens for WavCodec. Each of the 12.5 codec frames per second uses eight codebooks of 1,024 entries, giving 100 serialized tokens per second.

### Listen for the words

In [demo sample 3](https://max1wz.github.io/L3-SE-Demo-Page/), listen for the phrase after *“make psychology”*. The ASR transcripts in [Figure 6](https://arxiv.org/pdf/2605.08608v1#page=13) show how the recognized words change. These WER values describe one utterance, not the test set.

| Listen | Transcript excerpt | WER ↓ |
| :--- | :--- | ---: |
| [Noisy](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_noisy.wav) | … make psychology **directly visible** has to trust his memory … | 35.0% |
| [L3-SE](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_L3-SE%28ours%29.wav) | … make psychology **a record of behavior** has to trust his memory … | **0.0%** |
| [Clean](https://max1wz.github.io/L3-SE-Demo-Page/audio/sample_3_clean.wav) | … make psychology **a record of behavior** has to trust his memory … | 0.0% |

<a name="results"></a>

## 📊 Experimental Results

On simulated LibriSpeech, L3-SE had the lowest WER among the enhancement systems in [Table 5](https://arxiv.org/pdf/2605.08608v1#page=8). On DNS1 with reverberation, it had the lowest dWER among the **generative** systems in [Table 4](https://github.com/Max1Wz/L3-SE/blob/main/results/DNS1_synthetic/README.md#paper-results).

| Test set | Condition | Metric ↓ | Noisy | L3-SE |
| :--- | :--- | :--- | ---: | ---: |
| DNS1 | No reverb | dWER | 3.55 | **3.45** |
| DNS1 | With reverb | dWER | 10.1 | **8.42** |
| Simulated LibriSpeech | General SNR (−5 to 15 dB) | WER | 7.68% | **4.96%** |
| Simulated LibriSpeech | Low SNR (−5 to 5 dB) | WER | 12.0% | **7.13%** |

These scores come from the paper. DNS1 lacks manual transcripts, so **dWER** uses clean-speech transcriptions as pseudo-labels. Simulated LibriSpeech has reference transcripts for **WER**.

## 🙏 Acknowledgments

We thank the contributors to [PASE](https://github.com/cisco-open/pase), the authors of [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm), [Qwen3](https://github.com/QwenLM/Qwen3), [WavTokenizer](https://github.com/jishengpeng/WavTokenizer), [Vocos](https://github.com/gemelo-ai/vocos), [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec), [Spark-TTS](https://github.com/SparkAudio/Spark-TTS) and [SAC](https://github.com/Soul-AILab/SAC), and the organizers of the [DNS Challenge](https://github.com/microsoft/DNS-Challenge) and [URGENT 2026 Challenge Track 1](https://github.com/urgent-challenge/urgent2026_challenge_track1). See the [source notes](https://github.com/Max1Wz/L3-SE/blob/main/code/NOTICE.md) for attribution and licensing considerations.

<a name="citation"></a>

## 🔖 Citation

If you use L3-SE in your research, please cite the [paper](https://arxiv.org/abs/2605.08608). Machine-readable metadata is available in [CITATION.cff](https://github.com/Max1Wz/L3-SE/blob/main/CITATION.cff).

```bibtex
@article{wang2026l3se,
  title   = {Reducing Linguistic Hallucination in {LM}-Based Speech Enhancement via Noise-Invariant Acoustic-Semantic Distillation},
  author  = {Wang, Zheng and Rong, Xiaobin and Su, Hang and Tan, Tianyi and Wu, Junnan and Fan, Lichun and Luo, Zhenbo and Luan, Jian and Lu, Jing},
  journal = {arXiv preprint arXiv:2605.08608},
  year    = {2026},
  url     = {https://arxiv.org/abs/2605.08608}
}
```
