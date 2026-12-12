# LlamaHome

A Python project for training, serving and monitoring Hugging Face language models on your own hardware: a training pipeline with resource and cache management, an inference module, a FastAPI service, a command-line interface and a PyQt6 GUI. It is written for people who want to experiment with local model training and inference.

## Status

LlamaHome is alpha (`Development Status :: 3 - Alpha`, version 0.1.0) and has not been updated since January 2025. It is a work in progress, not a working product:

- The code is mid-refactor. Several modules import names that do not exist, for example `src/training/__init__.py` imports `ResourceMonitor` from `src/training/resources.py`, which defines `ResourceManager`, and `src/interfaces/cli.py` imports config classes that `src.training` does not export. Importing the training package or starting the CLI is therefore expected to fail until those are reconciled.
- `scripts/run.py` imports `src.core.pipeline`, which is not in the repository.
- `make setup` copies `config/training_config.toml.example` and `config/models.json.example`, which are not in the repository.
- The REST API in `src/interfaces/api.py` has no authentication and allows any CORS origin. Do not expose it on a network.
- Most of the files in `docs/` describe the intended design and were not checked against the code.

## Requirements

- Python 3.11 (`requires-python >=3.11`; `docs/Setup.md` says 3.13 is not supported)
- PyTorch 2 and the other dependencies in `pyproject.toml`; a CUDA GPU is optional
- Linux, macOS or Windows (`docs/Setup.md` recommends WSL2 on Windows)

## Install

There is no `requirements.txt`; dependencies are in `pyproject.toml`.

```bash
git clone https://github.com/zachshallbetter/LlamaHome.git
cd LlamaHome
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"          # or ".[test]" for just the test tools
cp .env.example .env             # model cache, logging and resource limits
```

Run everything from the repository root: the code imports itself as `src.*`, so it is not importable as a `llamahome` package after installing. Settings live in `config/*.toml`, described in [docs/Config.md](docs/Config.md).

## What is in the repository

| Path | Contents |
| --- | --- |
| `src/core/` | Configuration, attention modules, model management, resource and cache handling, logging |
| `src/training/` | Training pipeline, distributed training, checkpoints, optimization, monitoring |
| `src/inference/` | Inference pipeline, streaming output, manager |
| `src/data/` | Data storage, validation, conversion and analysis |
| `src/interfaces/` | Click CLI, FastAPI app (`/`, `/health`, `/predict`, `/train`, `/models`, `/config`) and GUI |
| `config/` | TOML settings and their schemas |
| `examples/` | Training, inference and resource-monitoring scripts |
| `tests/` | Pytest suites |

## Tests

[![LlamaHome test jobs and the prerequisites of the distributed test suite.](docs/diagrams/test-pipeline-dark.png)](docs/diagrams/test-pipeline-dark.png)

Generated with [GitHub Next’s Projections](https://github.com/githubnext/projections) from [test-pipeline.yml](https://github.com/zachshallbetter/LlamaHome/blob/589b8f96bb289d9e65554734374c3544d8dfbe0e/.github/workflows/test-pipeline.yml) at `589b8f96`. Refresh locally with `./docs/diagrams/refresh.sh <git-revision>` and update the source link to that revision.

```bash
make test-unit              # pytest tests/ -m "not integration and not performance and not specialized"
make test-integration
make test-coverage
```

The Makefile targets expect the `.venv` created above. The tests have not been run against the current code.

## Documentation

- [Architecture](docs/Architecture.md), [Setup](docs/Setup.md), [Configuration](docs/Config.md)
- [Training](docs/Training.md), [Inference](docs/Inference.md), [API](docs/API.md)
- [Performance](docs/Performance.md), [Security](docs/SECURITY.md), [Troubleshooting](docs/Troubleshooting.md)
- [Style guide](docs/Style.md), which also sets the Markdown rules enforced by `.trunk/configs/.markdownlint.yaml`
- [Changelog](CHANGELOG.md), [Contributors](CONTRIBUTORS.md)

## Contributing

Open an issue or a pull request on GitHub. Follow [docs/Style.md](docs/Style.md) and run `make lint` first. Commit messages use conventional prefixes such as `feat:` and `docs:`. See the [Code of Conduct](CODE_OF_CONDUCT.md).

## License

MIT. See [LICENSE](LICENSE).
