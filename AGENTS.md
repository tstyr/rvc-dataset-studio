# Repository instructions

- Keep machine-wide drivers and existing RVC installations intact.
- Use a feature branch and an independently reviewable PR.
- Keep model weights, source audio, secrets, personal data and generated exports out of Git.
- Report device results with the exact model, provider, hardware and measurement method.
- Update the phase evidence and remaining work in [the roadmap](docs/roadmap.md).
- Run Ruff and pytest before publication. Use generated audio in tests.

## Alpha handoff

The real RX 7600 checks cover Kim Vocal 2 on DirectML and BS-RoFormer FP32 on
TheRock. RVC compatibility is based on four exported WAVs read by the
`rvc-rocm-windows` preprocessor. RTX and Pascal verification requires access
to the physical devices. See [the roadmap](docs/roadmap.md) for remaining tests
and [the setup guide](docs/install-windows.md) for each isolated backend.
