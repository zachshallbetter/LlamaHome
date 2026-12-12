# LlamaHome adds Apple Silicon support

LlamaHome adds a PyTorch requirement for Apple Silicon and narrows FlashAttention support to Linux. The [source comparison](https://github.com/zachshallbetter/LlamaHome/compare/89911d703b9ca0be6e486577dc8e9551bf3a83dd...03800778c5dc03d24921a157f0f44a207f55acb4) is pinned to the revisions recorded in [comparison.json](comparison.json).

## Replay

With [Projections v0.5.0](https://github.com/githubnext/projections/releases/tag/v0.5.0), jq, and FFmpeg installed, run from this directory. The same saved comparison drives the still and the animation.

```sh
output=$(mktemp -d)
projections show --from comparison.json --theme dark --frames "$output/frames" --fps 8 --width 960 --height 600
jq -r '.frames | (.[] | "file \(.file)\nduration \(.durationMs / 1000)"), ("file \(.[-1].file)")' \
  "$output/frames/frames.json" > "$output/frames/frames.txt"
ffmpeg -loglevel error -f concat -i "$output/frames/frames.txt" -vf format=rgba \
  -fps_mode vfr -plays 0 -f apng "$output/change-dark.png"
```

For a new change, copy [the definition](projection.json) to `.github/projections/python-dependencies/projection.json` in a disposable checkout. From that checkout, run `projections compare BEFORE..AFTER -p python-dependencies --definition-revision working-tree --output comparison.json` and replay the new comparison with the commands above.
