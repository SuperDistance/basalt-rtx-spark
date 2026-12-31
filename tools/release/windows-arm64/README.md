# Basalt RTX Spark for Windows Arm64

This build runs Qwen3.8-Flash-Next and Qwen4-35B-A3B locally on the NVIDIA RTX Spark N1X integrated GPU (CUDA compute capability 12.1, `sm_121`). The archive includes the Arm64 engine and CUDA 13.5 cuBLAS libraries.

1. Install a current NVIDIA driver, the Microsoft Visual C++ Arm64 runtime and Python 3.12 or later for Windows Arm64. [Hardware and software requirements](docs/rtx-spark-setup.md#hardware)
2. Extract the entire ZIP. Run `setup.cmd` from the extracted folder. It creates a Python environment, then reads this machine's memory and the GPU's share of it and recommends a model, quant and port: Qwen3.8-Flash-Next `UD-IQ3_XXS` on 128 GB machines, Basalt's Qwen4-35B-A3B `NVFP4` pack on 32 to 64 GB. It writes `basalt_config.json` with this machine's best settings (for Qwen4-35B-A3B the n-gram table goes on the GPU when the GPU's share has room for it, else in RAM when RAM has room) and offers to download the pack. Allow about 115 GB of free space for Flash-Next or 48 GB for Qwen4-35B-A3B, including the n-gram table the server writes beside the pack on its first start.
3. Run `start.cmd` and wait for `weights loaded`. It prints the dashboard address (by default [127.0.0.1:8080](http://127.0.0.1:8080/)), the API address for OpenAI- and Anthropic-compatible clients and the model name. Run `start.cmd --setup` to choose another model, quant or port.

**Upgrading:** run `update.cmd` in your install. It shows the latest release (and the newest pre-release), downloads the one you pick, checks its SHA-256, unpacks it beside the current folder and starts its `setup.cmd`. `start.cmd` prints one line a day when a newer release is out. A ZIP you downloaded yourself works the same way: extract it anywhere and run its `setup.cmd`.

`setup.cmd` finds the earlier install (beside it, in Downloads, Desktop or Documents) and asks what to do with it: **move** its models and settings in, without copying the packs, then clean the earlier folder up or keep it; **share** its models through hard links and leave the earlier install working; or **leave** it alone. A move stops the old server first and points a scheduled task that started the old folder at the new one. Setup then walks through the model, the settings recommended for your memory and GPU split (accept them, or change slots, context, where the n-gram table lives, pictures, the uncensored name and the port), and the download.

Each model can answer under two names from one loaded copy. Use `flash-next` or `qwen4-35b-a3b` for the base model. The second name, `flash-next-uncensored` or `qwen4-35b-a3b-uncensored`, selects a [named projection adapter](docs/configuration/adapters.md). Check the names at `http://127.0.0.1:8080/v1/models`.

Extract each version into its own folder. Setup skips nested installs and leaves an earlier install alone if it cannot read its settings. If a scheduled task still points to the earlier folder after a move, setup keeps that folder. Update the task or launcher to use the new path before restarting.

Basalt 0.12 reads the second name from a separate `base` and `adapter` entry. The upgrade tool converts both names written by earlier setup versions. It also renames `parallel` to `max-running` unless the section already sets `max-running`, in which case it keeps that value. When it changes the configuration, it saves the original as `basalt_config.json.previous`.

The configurations enable four slots and INT8 KV; Flash-Next gets 262,144 tokens per slot and a speculative window of eight. [Client guide](docs/rtx-spark-setup.md#use-it-from-your-tools) · [Measured performance and GPU comparisons](https://github.com/SuperDistance/basalt-rtx-spark#results)
