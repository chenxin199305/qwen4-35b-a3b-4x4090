# Build vLLM 0.34 with the Qwen4 MoE path

The official Qwen4-35B-A3B config declares `model_type=qwen4_moe` and
`architectures=[Qwen4MoeForConditionalGeneration]`. As of 2026-12-04 that
architecture is **not** in any pip release. It lives in vLLM PR
[#71659](https://github.com/vllm-project/vllm/pull/71659), and the official
recipe ships a dedicated `vllm/vllm-openai:qwen4` image.

This host has no Docker daemon and driver 570, so the recipe is a source build
against CUDA 12.8 / torch 2.14 cu126.

## 1. Isolated venv

```bash
uv venv "$HOME/vllm-034-venv" --python /usr/bin/python3.11
VENV="$HOME/vllm-034-venv"

# torch 2.14 cu126 (the last CUDA 12.6 build)
uv pip install --python "$VENV/bin/python" \
  --index-url https://download.pytorch.org/whl/cu126 \
  torch==2.14.0 torchvision==0.29.2 torchaudio==2.11.1 torchcodec==0.17.0
```

If the NVIDIA wheels time out, install them from a mirror first:

```bash
uv pip install --python "$VENV/bin/python" \
  nvidia-cudnn-cu12==9.10.2.21 nvidia-cublas-cu12==12.8.5.5 \
  nvidia-nccl-cu12==2.29.3 nvidia-nvshmem-cu12==3.4.5
```

## 2. vLLM source at the Qwen4 commit

```bash
git clone --depth 1 --branch v0.34.0 \
  https://github.com/vllm-project/vllm.git "$HOME/src/vllm-0.34.0"
cd "$HOME/src/vllm-0.34.0"
git fetch --depth 1 origin refs/pull/71659/head:qwen4-moe
git checkout qwen4-moe
```

Verify the registry entry before building:

```bash
grep -n Qwen4Moe vllm/model_executor/models/registry.py
# "Qwen4MoeForConditionalGeneration": ("vllm.models.qwen4_exp", ...)
```

## 3. Build dependencies

vLLM fetches cutlass, flash-attention and triton kernels with CMake. On a slow
GitHub link, pre-fetch them and point the build at local copies.

```bash
mkdir -p "$HOME/src"
git clone --depth 1 --branch v4.7.1 \
  https://github.com/NVIDIA/cutlass.git "$HOME/src/cutlass-4.7.1"

git init "$HOME/src/vllm-flash-attn"
cd "$HOME/src/vllm-flash-attn"
git remote add origin https://github.com/vllm-project/flash-attention.git
git fetch --depth 1 origin 1b32c5caf71f5183248bdeda0855d4669b1d8744
git checkout FETCH_HEAD
# The FA build expects csrc/cutlass; reuse the cutlass checkout.
ln -s "$HOME/src/cutlass-4.7.1" csrc/cutlass

curl -L -o /tmp/triton-3.5.1.tar.gz \
  https://codeload.github.com/triton-lang/triton/tar.gz/refs/tags/v3.5.1
mkdir -p "$HOME/src/triton-3.5.1"
tar -xzf /tmp/triton-3.5.1.tar.gz -C "$HOME/src/triton-3.5.1" --strip-components=1
```

## 4. Python build dependencies

```bash
uv pip install --python "$VENV/bin/python" \
  -r "$HOME/src/vllm-0.34.0/requirements/common.txt"

uv pip install --python "$VENV/bin/python" \
  cmake ninja packaging setuptools setuptools-scm setuptools-rust \
  wheel build jinja2 regex protobuf pybind11 numpy numba
```

`requirements/cuda.txt` also pins CUDA 13-only packages
(`nvidia-cutlass-dsl[cu13]`, `humming-kernels[cu13]`, `tilelang`). They are not
needed for the SM89 build; install them only if the wheel import complains.

## 4b. SM89 / GCC 11 adjustment

vLLM 0.34's CMake refuses GCC < 13 because DeepGEMM and DeepSelect use C++20
`<format>` in host code. Those projects are Hopper/Blackwell-only; on Ada they
are not used. This recipe disables them instead of installing a second
toolchain:

- In `CMakeLists.txt`, replace the DeepGEMM include with
  `set(deepgemm_SOURCE_DIR ...)` and comment out the `deepselect`,
  `fmha_sm100`, `flashmla`, `flashkda` and `tml_fa4` includes.
- In `setup.py`, keep only `vllm.vllm_flash_attn._vllm_fa2_C` in the CUDA
  extension list; drop FA3, FA4, FlashMLA, DeepSelect, FlashKDA, DeepGEMM,
  `fmha_sm100` and `tml_fa4`.

The model path on SM89 uses the standard FusedMoE backend, not DeepGEMM
MegaMoE. If you build on a host with GCC 13 and Hopper/Blackwell cards, keep
the upstream files and ignore this section.

## 5. Build

```bash
cd "$HOME/src/vllm-0.34.0"
export VENV="$HOME/vllm-034-venv"
export CUDA_HOME=/usr/local/cuda-12.8
export VLLM_TARGET_DEVICE=cuda
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=16
export VLLM_CUTLASS_SRC_DIR="$HOME/src/cutlass-4.7.1"
export VLLM_FLASH_ATTN_SRC_DIR="$HOME/src/vllm-flash-attn"
export TRITON_KERNELS_SRC_DIR="$HOME/src/triton-3.5.1/python/triton_kernels/triton_kernels"
export RUSTUP_TOOLCHAIN=stable   # avoid downloading the pinned 1.95 toolchain
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64"

"$VENV/bin/python" setup.py bdist_wheel --dist-dir "$HOME/src/dist"
```

Install the wheel:

```bash
uv pip install --python "$VENV/bin/python" "$HOME/src/dist/vllm-0.34.0"*.whl
"$VENV/bin/python" -c "import vllm; print(vllm.__version__)"
```

The Rust frontend is optional (`VLLM_REQUIRE_RUST_FRONTEND` is unset). The
Python `qwen4` reasoning and tool parsers are sufficient for this recipe.

## 6. Verify before serving

```bash
"$VENV/bin/python" - <<'PY'
from vllm.model_executor.models.registry import ModelRegistry
print("Qwen4MoeForConditionalGeneration" in ModelRegistry.get_supported_archs())
PY
```

Then:

```bash
./scripts/serve.sh DRY_RUN=1
./start.sh --wait
```

## Why not 0.33?

vLLM 0.33 has `qwen4_exp` but no `qwen4_moe` entry. The official checkpoint's
config will be rejected. The value is in the PR, not the version number.

## Why not the Docker image?

`vllm/vllm-openai:qwen4` is the official path, but it needs a working Docker
daemon and a CUDA 13-capable driver. This host has neither. A source build is
the supported fallback.
