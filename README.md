# RoSe-Mix (PyTorch)

This repository is a cleaned PyTorch implementation of **RoSe-Mix: Robust and Secure Deep Neural Network Watermarking in Black-Box Settings via Image Mixup**.

RoSe-Mix combines two ideas:

- **RoSe-style keyed hashing** to derive secret watermark parameters from a private owner key.
- **Mixer-style image Mixup** to create trigger samples whose labels are soft mixtures, improving robustness and avoiding a fixed trigger set at verification time.

The code in this release is organized around the paper’s main workflow:

1. train a clean host model,
2. derive keyed watermark parameters,
3. generate watermark triggers for training and verification,
4. train a watermarked model on clean data plus watermark triggers,
5. evaluate clean accuracy and watermark recovery under removal-oriented attacks.

## What this release fixes

The original folder contained several large, duplicated scripts and result dumps. This release keeps the scientific intent but corrects several implementation issues in the legacy artifacts:

- the keyed hash now uses **all selected key images**, not only the last one,
- the Dirichlet parameters are **derived deterministically from the keyed hash**, matching the manuscript more closely,
- the paper defaults are exposed through configs, including `k=2` for MNIST, FashionMNIST, and CIFAR-10, and `k=7` for GTSRB,
- the GTSRB configuration uses **ResNet50**, matching the paper.

## Repository layout

```text
configs/                 Example experiment configs
scripts/                 Thin entrypoint wrappers
src/rosemix/             Package code
tests/                   Deterministic unit-style checks
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Quick start

Run a synthetic smoke experiment:

```bash
rosemix --config configs/debug_fake_mnist.yaml
```

Run a paper-style MNIST configuration:

```bash
rosemix --config configs/mnist.yaml --set watermark.owner_key=my-private-key
```

Run a stronger reduced-budget CIFAR-10 validation:

```bash
rosemix --config configs/cifar10_smoke.yaml --set watermark.owner_key=my-private-key
```

Run a longer CPU-oriented CIFAR-10 reproduction pass:

```bash
rosemix --config configs/cifar10_cpu_repro.yaml --set watermark.owner_key=my-private-key
```

If you already have an extracted local CIFAR-10 copy, override the dataset root and disable downloads:

```bash
rosemix \
  --config configs/cifar10_smoke.yaml \
  --set dataset.root=/path/to/cifar10-parent-dir \
  --set dataset.download=false \
  --set watermark.owner_key=my-private-key
```

Override any config value from the command line:

```bash
rosemix \
  --config configs/cifar10.yaml \
  --set training.epochs=10 \
  --set output.experiment_name=cifar10-short
```

## Supported datasets and models

- `mnist` -> `lenet5`
- `fashionmnist` -> `lenet5`
- `cifar10` -> `vgg19`
- `transfer_cifar10` -> `resnet50` with ImageNet initialization
- `gtsrb` -> `resnet50`
- `fake_mnist` and `fake_cifar10` for smoke tests

## Expected dataset layout

For `mnist`, `fashionmnist`, and `cifar10`, the repository uses standard `torchvision` datasets.

For `gtsrb`, point `dataset.root` to a directory containing:

```text
data/gtsrb/
  Train/
    0/
    1/
    ...
    42/
  Test/
    0/
    1/
    ...
    42/
```

## Outputs

Each run writes to `outputs/<experiment_name>/`:

- `resolved_config.json`
- `watermark_bundle.json`
- `summary.json`
- `paper_metrics.json`
- `REPORT.md`
- `checkpoints/benign.pt`
- `checkpoints/watermarked.pt`

`summary.json` records:

- clean test accuracy (`TA`)
- watermark recovery on training triggers (`RecTr`)
- watermark recovery on verification triggers (`RecTs`)
- attack-stage metrics for fine-tuning, pruning, dynamic quantization, JPEG, and usurper evaluation

## Validation Status

The repository has been validated at three levels:

- deterministic unit tests for watermark hashing, trigger generation, and report extraction,
- synthetic end-to-end smoke runs using `FakeData`,
- reduced-budget real-data CIFAR-10 runs against a local extracted dataset copy.

The strongest completed local real-data validation used the CIFAR-10 + VGG19 path with a reduced CPU-oriented budget and produced a full artifact bundle:

- benign training checkpoint,
- watermarked training checkpoint,
- attack-stage evaluation outputs,
- `paper_metrics.json` and `REPORT.md`.

This means the repository is release-ready as a runnable public codebase, but it should still be described as a **validated reference implementation**, not as a full paper-reproduction release.

## Known Limitations

- Full paper-budget reproductions have not yet been completed for all datasets and attack tables.
- The longer CIFAR-10 validation was run on CPU with a reduced subset budget, so its accuracy numbers are not expected to match the paper.
- Dynamic `qint8` quantization is validated; float16 quantization depends on the active PyTorch backend and may not be available on every platform.
- The example configs intentionally use placeholder owner keys and should be overridden for real ownership claims.

## License

This repository is released under the [MIT License](LICENSE).

## Notes on paper alignment

The repository is centered on the paper’s core method and attack story. It intentionally keeps the release surface small and explicit:

- watermark generation is keyed and deterministic,
- trigger datasets are generated as mixed samples with soft labels,
- training and verification use separate trigger draws,
- attack evaluation is exposed through config-driven stages.

Static full-model post-training quantization paths from the legacy scripts were highly backend-dependent. This release ships a validated dynamic `qint8` path and exposes float16 quantization as a best-effort option when the active PyTorch backend supports it, while keeping the rest of the paper workflow intact.

## Citation

```bibtex
@article{elhajjar2025rosemix,
  title   = {RoSe-Mix: Robust and Secure Deep Neural Network Watermarking in Black-Box Settings via Image Mixup},
  author  = {El Hajjar, Tamara and Lansari, Mohammed and Bellafqira, Reda and Coatrieux, Gouenou and Kapusta, Katarzyna and Kallas, Kassem},
  journal = {Machine Learning and Knowledge Extraction},
  year    = {2025}
}
```
