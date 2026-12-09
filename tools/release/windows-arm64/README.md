# Basalt RTX Spark for Windows Arm64

This build runs Qwen3.8-Flash-Next and Qwen4-35B-A3B locally on the NVIDIA RTX Spark N1X integrated GPU (CUDA compute capability 12.1, `sm_121`). The archive includes the Arm64 engine and CUDA 13.5 cuBLAS libraries.

1. Install a current NVIDIA driver, the Microsoft Visual C++ Arm64 runtime and Python 3.10 or later for Windows Arm64. [Hardware and software requirements](docs/rtx-spark-setup.md#hardware)
2. Extract the entire ZIP. Run `setup.cmd` from the extracted folder. It creates a Python environment, then reads this machine's memory and the GPU's share of it and recommends a model, quant and port: Qwen3.8-Flash-Next `UD-IQ3_XXS` on 128 GB machines, Basalt's Qwen4-35B-A3B `NVFP4` pack on 32 to 64 GB. It writes `basalt_config.json` and offers to download the pack. Allow about 115 GB of free space for Flash-Next or 48 GB for Qwen4-35B-A3B, including the n-gram table the server writes beside the pack on its first start.
3. Run `start.cmd` and wait for `weights loaded`. It prints the dashboard address (by default [127.0.0.1:8080](http://127.0.0.1:8080/)), the API address for OpenAI- and Anthropic-compatible clients and the model name. Run `start.cmd --setup` to choose another model, quant or port.

Each model answers under two model names from one loaded copy: `flash-next` or `qwen4-35b-a3b` is the model as released, `flash-next-uncensored` or `qwen4-35b-a3b-uncensored` the same weights with a refusal vector, so it answers what the model would refuse. Check both names at `http://127.0.0.1:8080/v1/models` and pick one per request. [How it works](https://github.com/SuperDistance/basalt-rtx-spark#uncensored-serving-out-of-the-box)

The configurations enable four slots and INT8 KV; Flash-Next gets 262,144 tokens per slot and a speculative window of eight. [Client guide](docs/rtx-spark-setup.md#use-it-from-your-tools) · [Measured performance and GPU comparisons](https://github.com/SuperDistance/basalt-rtx-spark#results)
