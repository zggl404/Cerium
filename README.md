# Cerium: A Multi-GPU Framework for Terabyte-Scale Encrypted Inference

**Cerium is a multi-GPU framework for compiling and running terabyte-scale encrypted inference workloads.** It combines a Python-facing DSL, compiler optimizations, CUDA code generation, and a distributed runtime for CKKS homomorphic encryption.

> [!WARNING]
> Cerium is a research prototype built for benchmarking. It is not intended for production use.

Cerium is designed for researchers and systems developers exploring high-performance encrypted inference. Define a computation in the Python DSL, compile it, and run it with the CKKS runtime. The examples introduce this workflow and the benchmarks show it on larger workloads.

## What Cerium provides

- A Python DSL and bindings for describing encrypted workloads.
- A compiler with optimization passes, partitioning, and CUDA code generation.
- A multi-GPU runtime for CKKS evaluation, memory management, CUDA execution, and NCCL communication.
- Reproducible benchmark workloads for bootstrapping, ResNet-20, BERT-Base, and Llama 3.1-8B.

## How it fits together

```text
Python DSL / workload definition
            │
            ▼
 Cerium compiler and optimization passes
            │
            ▼
 CUDA code generation and multi-GPU partitioning
            │
            ▼
 CKKS runtime, CUDA execution, and NCCL communication
```

## Get started

### Prerequisites

Cerium is built in Docker. The host system needs Linux, Docker, NVIDIA Container Toolkit, and an NVIDIA driver compatible with CUDA 13.3.

The container environment uses Ubuntu 22.04, CUDA 13.3, GCC/G++ 12, CMake, Microsoft SEAL 4.1.1, NCCL 2.30.7, and Python 3.12. The default build targets GPU compute capabilities `80;86;89;90;100;120`; pass an alternative value as the first argument to `build_cerium.sh` when needed.

### Supported GPU architectures

| GPU architecture | Example GPU | CUDA compute capability |
| --- | --- | --- |
| NVIDIA Ampere | A100 | `80` |
| NVIDIA Hopper | H100 | `90` |
| NVIDIA Blackwell | B200 | `100` |

To build for other GPUs, pass a semicolon-separated CMake CUDA architecture list as the first argument to `build_cerium.sh`. For example, to build only for Ampere, Hopper, and Blackwell:

```bash
bash build_cerium.sh "80;90;100"
```

### Build

#### 1. Build the container

From the repository root, initialize submodules and build the Cerium development container:

```bash
git submodule update --init --recursive
docker build -t cerium/build-cu13.3:v1 docker/
```

#### 2. Build Cerium

Build the compiler and runtime inside the container, then create the Python environment used by the examples and benchmarks:

```bash
bash build_cerium.sh
bash activate_cerium_venv.sh
```

## Programming examples

For small DSL and runtime tutorials covering arithmetic, rotation, rescaling, periodic plaintexts, and function calls, see the [examples](examples/README.md).

## Benchmarks

Each benchmark has its own compile and run scripts. Start with bootstrapping after building Cerium:

```bash
cd benchmarks/bootstrap_32K
bash compile.sh
bash run_bootstrap_benchmarks.sh
```

The runner detects visible GPUs and evaluates supported 1-, 2-, 4-, and 8-GPU configurations. Other benchmarks are listed below.

| Workload | Location | Run |
| --- | --- | --- |
| Bootstrapping | `benchmarks/bootstrap_32K/` | `bash compile.sh && bash run_bootstrap_benchmarks.sh` |
| ResNet-20 | `benchmarks/resnet20/` | `bash compile.sh && bash run_resnet_benchmarks.sh` |
| BERT-Base | `benchmarks/bert_base/` | `bash compile.sh && bash run_bert_benchmarks.sh` |
| Llama 3.1-8B | `benchmarks/llama/` | See its [setup guide](benchmarks/llama/README.md). |

To obtain access to the Llama 3.1-8B model weights, visit [`meta-llama/Llama-3.1-8B`](https://huggingface.co/meta-llama/Llama-3.1-8B), then follow the Llama setup guide.

## Native ResNet-20 profiling on A100

Inside an existing Linux CUDA 12.x development container, use the native entry
point from the repository root. It builds only the single-GPU B33 workload for
SM 80. It invokes CMake, Make and Nsight Systems directly and does not start
another container.

```bash
git clone --recursive --branch codex/resnet20-six-category-profile \
  https://github.com/zggl404/Cerium.git
cd Cerium
bash benchmarks/resnet20/profile_native.sh
```

Use a CUDA toolkit with `nvcc`, a compatible C++17 host compiler, Git, Make,
CMake 3.22+, Python 3 with development headers and pip, and NCCL development
files. Profiling additionally needs a visible GPU, `nsys`, `libcudart.so` and
`libnvToolsExt.so.1`. The first build retrieves SEAL 4.1.1 and fmt 9.1.0
under `.native/` and installs NumPy and tqdm there if missing. To reuse local
dependencies, set `SEAL_DIR` to the folder containing `SEALConfig.cmake` and
put the fmt 9.1.0 sources under `.native/fmt/`.

| Command | Purpose |
| --- | --- |
| `bash benchmarks/resnet20/profile_native.sh check` | Check the toolchain, Python packages and profiler before building. CMake checks NCCL and SEAL at build time. |
| `bash benchmarks/resnet20/profile_native.sh build` | Compile without profiling. No Nsight Systems installation is required. |
| `bash benchmarks/resnet20/profile_native.sh profile` | Collect a new trace with the existing build and print the table. |

By default the script targets `CUDA_ARCH=80` and uses `JOBS=8`. It respects
`CUDA_VISIBLE_DEVICES` and otherwise selects device 0. Set `PYTHON`, `CUDA_HOME`,
`NVCC`, `NCCL_ROOT_DIR` or `NSYS` for nonstandard installations. The native
model files go in `benchmarks/resnet20/outputs/native-sm80/`. For offline
replay use this directory as `--outputs`. Build logs and profiling results
are kept under `benchmarks/resnet20/logs/`.

## ResNet-20 kernel timing

After building Cerium and compiling ResNet-20, run the following from the repository root in the CUDA environment with Cerium's Python dependencies and Nsight Systems. Set `NSYS` to the path of the `nsys` executable if necessary.

```bash
python3 benchmarks/resnet20/profile_resnet20.py
```

The profiler runs the native single-GPU B33 model with CUDA Graphs. It uses bundled image 0 for warm-up and images 1–5 for measurement. Allow about 12 GiB of temporary disk space for fresh evaluation keys and plaintexts. Existing benchmark inputs are left untouched.

The command prints a Markdown table and saves `table.md`, CSV breakdowns, `profile.json`, logs and the raw trace under a new `benchmarks/resnet20/logs/six-category-*/` directory. Only the table goes to stdout. Times and launch counts are per image. Percentages use unrounded GPU kernel durations. Kernel Sum counts overlapping launches in full and excludes transfers, setup, encryption and decryption.

NTT includes both transform directions and fused correction. BConv covers base conversion. IP covers evaluation-key products. Elem-Op covers other arithmetic. Fused combines evaluation-key and plaintext products within one kernel, including ReLU scalar products. Other covers permutations, moves and remaining recognized conversions. The profiler checks each graph against the generated CUDA and IR before reporting totals.

To regenerate the table from an earlier run without a GPU, pass its SQLite export and the matching generated sources. Preserve the `partition_0/ll.functions` and `partition_0/kernels_*.cu` files for all three modules.

```bash
python3 benchmarks/resnet20/profile_resnet20.py \
  --sqlite /path/to/graph.sqlite --outputs /path/to/outputs
```

## Repository guide

| Path | Description |
| --- | --- |
| `cerium/compiler/` | Frontend, optimization passes, partitioning, and CUDA code generation. |
| `cerium/runtime/` | CKKS operations, evaluation, memory management, CUDA, and NCCL runtime support. |
| `cerium/python/` | Python DSL and bindings. |
| `examples/` | Small programs and runners that introduce the DSL and runtime. |
| `benchmarks/` | End-to-end encrypted-inference workloads. |
| `docker/` | Build image definition and SEAL installer. |

## Paper

Cerium is described in [*Cerium: A Multi-GPU Framework for Terabyte-Scale Encrypted Inference*](https://doi.org/10.1145/3830418.3843864), presented at SOSP ’26.

> Siddharth Jayashankar, Joshua Kim, Michael B. Sullivan, Wenting Zheng, and Dimitrios Skarlatos. 2026. *Cerium: A Multi-GPU Framework for Terabyte-Scale Encrypted Inference.* In ACM SIGOPS 32nd Symposium on Operating Systems Principles (SOSP ’26), September 29–October 02, 2026, Prague, Czech Republic. ACM, New York, NY, USA, 18 pages. [https://doi.org/10.1145/3830418.3843864](https://doi.org/10.1145/3830418.3843864)

If you use Cerium in your research, please cite:

```bibtex
@inproceedings{jayashankar2026cerium,
  author    = {Siddharth Jayashankar and Joshua Kim and Michael B. Sullivan and Wenting Zheng and Dimitrios Skarlatos},
  title     = {Cerium: A Multi-GPU Framework for Terabyte-Scale Encrypted Inference},
  booktitle = {Proceedings of the ACM SIGOPS 32nd Symposium on Operating Systems Principles (SOSP '26)},
  year      = {2026},
  month     = sep,
  address   = {Prague, Czech Republic},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3830418.3843864},
  numpages  = {18}
}
```

## Contributing

Cerium is an active research codebase. If you extend the compiler, runtime, or workloads, please keep benchmark scripts reproducible and document hardware, software, and configuration assumptions.

## License

Cerium is licensed under Apache-2.0. See [LICENSE.txt](LICENSE.txt). External dependencies and the Llama model are subject to their respective licenses.
