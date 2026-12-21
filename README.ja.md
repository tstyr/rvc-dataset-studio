# RVC Dataset Studio

Windows 11でRVC v2用の学習データセットを作る公開OSSです。音声・動画の登録、
URLからの取得、2ステム分離、クリーニング、音声分割、話者確認、WAV出力を一つの
プロジェクトで処理します。使用許諾を得た音源を対象にしてください。

## 起動

[Windowsセットアップ](docs/install-windows.md)に従い、Python実行環境とFFmpegを用意します。
AMD Radeon RX 7600ではDirectMLとKim Vocal 2の組み合わせから試せます。

```powershell
.\scripts\setup-windows.ps1 -Backend DirectML -Speaker
.\Start-Studio.bat
```

1. プロジェクトを作成し、音源をドラッグ＆ドロップします。
2. 分離モデル、会話／歌唱、必要なクリーニングを選んで一括処理します。分離モデルは必要時に取得します。
3. 波形、スペクトログラム、ピッチ分布と推定評価を確認し、必要に応じて採用・除外を指定します。
4. 32／40／48 kHzのモノラルWAVをフォルダまたはZIPに出力します。学習画面では `wavs` を選び、
   分割済みのクリップを使う場合は切断を `Skip`、正規化を `none` に設定します。

AMD Radeon RX 7600では、DirectML／MDXとTheRock／BS-RoFormerの実モデル推論を確認済みです。
GTX 1070では、DirectML／MDX（Kim Vocal 2）の実モデル推論と、CUDA Legacy／Torchワーカーの
構成確認（ランダム重み）まで実施済みです。BS-RoFormerの実重みは元チェックポイントの条件が未確認のため未実施です
（[GTX 1070検証記録](docs/gtx1070-validation.md)）。RTXは実機未検証です。詳しい条件は[互換性](docs/compatibility.md)と
[実測記録](docs/benchmark.md)を参照してください。

[English](README.md) · [設計](docs/architecture.md) · [調査](docs/research.md) · [進捗](docs/roadmap.md)
