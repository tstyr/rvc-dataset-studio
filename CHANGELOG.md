# Changelog

## Unreleased

- Verify Kim Vocal 2 on a GTX 1070 through DirectML and the CUDA Legacy Torch runtime with a
  random-weight network of the production architecture ([record](docs/gtx1070-validation.md)).
- Fix installed layouts where the Studio environment shadowed a worker's ONNX Runtime
  (`DmlExecutionProvider unavailable`).
- Make `--backend auto --no-cpu-fallback` honour the no-CPU guarantee.
- Add `scripts/make-fixture.ps1` for reproducible diagnostic audio.

## 0.1.0a1

- Add a bilingual PySide6 desktop and CLI for local and URL audio acquisition,
  isolated MDX and BS-RoFormer inference, cleanup, slicing and speaker review.
- Add project checkpoints, cancellation, resume and manual quality decisions.
- Export mono PCM WAV with JSON and CSV and an optional ZIP wrapper.
- Verify model inference on RX 7600 with DirectML and TheRock.
- Add Windows setup, a portable folder builder and hardware diagnostics.
