# Support matrix

| | Supported |
|---|---|
| Device | Apple silicon GPU through PyTorch `mps` |
| macOS | 26 or later, which `kernels` requires for Metal. Tested on 27.2. |
| dtypes | Input and weight each in fp32, fp16 or bf16 |
| Width | 2 to 8. Benchmarked at 4 (Mamba). |
| Layouts | Channel-first and channel-last, any strides |
| Size | One batch entry must span fewer than 2^32 elements (see [Limits](limits.md)) |

## torch versions

| torch | Release build | Test suite (25462 cases) | Benchmarks |
|---|---|---|---|
| 2.16 | yes | 17686 pass, 7776 skipped | yes |
| 2.15 | yes | 17686 pass, 7776 skipped | no |
| 2.11 to 2.14 | not built | not run | no |
| 2.10 | yes | 17686 pass, 7776 skipped | no |

The test suite is the upstream parameter grid; the skipped cases are combinations that upstream does not support
either. It ran against both the release build and the source build for each of the three versions. Python was
3.14 for torch 2.16 and 3.13 for the others.

## Chips

| Chip | Tested |
|---|---|
| M4, 16 GB | yes |
| Everything else | no |
