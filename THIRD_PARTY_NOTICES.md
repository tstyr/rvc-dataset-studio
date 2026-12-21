# Third-party notices

The Studio source is MIT. These dependencies are obtained separately.

| Component | License and source |
|---|---|
| NumPy, SciPy | BSD-3-Clause ([NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt), [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt)) |
| SoundFile | [BSD-3-Clause, libsndfile LGPL](https://github.com/bastibe/python-soundfile) |
| WebRTC VAD Python wheels | [MIT wrapper and BSD WebRTC code](https://github.com/daanzu/py-webrtcvad-wheels) |
| PySide6 / Qt | [LGPLv3/GPLv3 or commercial](https://doc.qt.io/qtforpython-6/licenses.html) |
| ONNX Runtime | [MIT and third-party notices](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) |
| PyTorch and BS-RoFormer implementation | [PyTorch license](https://github.com/pytorch/pytorch/blob/main/LICENSE), [BS-RoFormer MIT](https://github.com/lucidrains/BS-RoFormer/blob/main/LICENSE) |
| Sherpa-ONNX | [Apache-2.0](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE) |
| yt-dlp | [Unlicense for Python package](https://github.com/yt-dlp/yt-dlp#licensing) |
| FFmpeg | [LGPL or GPL depending on build](https://ffmpeg.org/legal.html) |

Kim Vocal 2 weights are by Kimberley Jensen. The author gave separate
[permission for use, including commercial use](https://github.com/KimberleyJensen/kmdx-net_music-source-separation/issues/3).
Credit Ultimate Vocal Remover (Anjok07 and aufr33) for the public model catalog.
Weights are downloaded on request. External model entries must identify their
own terms and source.

The viperx BS-RoFormer weights and their ONNX conversion have separate origin
and terms. See the [Torch model card](https://huggingface.co/puar-playground/bs-roformer)
and [ONNX model card](https://huggingface.co/xycld/BS-RoFormer-ONNX) before use.
Speaker models are user-supplied. See the
[WeSpeaker provenance discussion](https://github.com/k2-fsa/sherpa-onnx/issues/4410)
and [pyannote segmentation model card](https://huggingface.co/pyannote/segmentation-3.0).
