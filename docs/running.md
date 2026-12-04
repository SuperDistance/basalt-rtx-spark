# Running the server

Settings: [configuration](configuration/index.md). Diagnostic flags: `bin/basalt --help`. Several models: [models and the router](configuration/models.md).

For local Windows Arm64 installation, model download and client endpoints, use the [RTX Spark setup guide](rtx-spark-setup.md).

## Start-up

The page is up at once and the model loads behind it. The header reads `Loading` with the percent over a progress bar while weights load; choosing a model in the picker loads it. `/health` and `/metrics`
show the load: `load.percent` and `load.gib`, the GiB placed so far in one figure over every byte the model loads (a card, a second card, RAM), where it was one figure per target. A failed start-up load ends the server. Requests wait during a load and get a 503 if it fails.

## Concurrent requests: `--parallel N`

On a single RTX Spark N1X, serving Flash-Next without explicit slot settings selects four full-context slots, each with a 262,144-token limit and INT8 KV by default. [Verified settings and cold-join workload](../benchmarks/feature-coverage.md)

With explicit slot settings, `--parallel N` (1 to 8) serves N requests at once in batch slots. Further requests wait in arrival order. `--max-context` is shared:
each slot holds `max-context / N` tokens (`--parallel 4 --max-context 262144` gives four slots of 65,536). A request longer than its slot
is refused with a 400 that names the length. `--slot-full-context` gives every slot the whole `--max-context`, at N times the KV cache.

Each slot keeps two checkpoints (end of the system prompt, last turn), so requests that share a long system prompt read it once.

The engine tokenizes every prompt and matches it against what each slot holds. A reply the client sends back unchanged continues the
slot's own tokens even when the model wrote it in other pieces than the tokenizer cuts the same bytes into (not with images).

### Session affinity

With `--parallel`, a request that names its session goes to the slot that session last used, so the next turn continues the K/V already
there. The session is the first of these headers that is set, then the request body's `session_id`: `x-llm-flow-id`,
`x-claude-code-session-id`, `x-session-id`, `x-session-affinity`. A request with none picks a slot by the longest shared prefix, then
the least recently used. When the session's slot is busy, the request takes that normal pick and the session's slot becomes the new
one. Claude Code sends one `x-claude-code-session-id` for a session and its parallel subagents, so their overlapping requests spread
over slots.

### Prompts beside decoding slots

A prompt of up to 2,048 tokens is read at once, and the slots wait about a second. A longer one is read beside them, on its own thread,
while the slots keep decoding. A short request that arrives meanwhile goes first at the end of the current chunk.

## The console log

Every line starts with `[server]`. Values are `key=value`. Start-up prints a legend, a line per model, `ready`, `loaded`, `kv`, `slots`.
While a prompt is read, a slot prints `pp=<read>/<total>` with the rate. While requests generate, a `live` line appears every 2 s.
Each request ends with one `done` line:

```
[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%
```

- `pp=<prompt tokens>/<cached>c`: the rate counts newly read tokens only.
- `acc`: drafts accepted over drafts offered. `dl`: tokens per window, from the engine's own window count over the whole request (its solo and batch runs and every pass). With `--parallel` a window serves every busy slot in a fixed number of rows, so `dl` falls toward 1.0 as the slots fill. Both are absent when the request did not draft.
- `end`: `stop`, `length`, `cancelled`, `disconnect` or `error`.
- `hit`: expert cache hit rate. `pcie`: share of routed experts read over PCIe.

The engine's own `basalt ...` lines go to `~/.cache/basalt/<id>/engine.log`, one folder per model file (`<id>` is 16 hex digits
taken from the file); `[server] engine log: PATH` names it at start. A log of 10 MiB or more moves to `engine.log.1` at the
next start. An engine that dies of a fault or an unhandled exception writes a `basalt crash: error: ...` line (the fault, the stage
it was in) and the server's warning quotes it with the exit status. The folder also holds the conversation
cache. Nothing is unpacked from the model file: the server reads the tokenizer from its sections, and the engine and `basalt-vision`
read the vision projector inside it.

## The stats page

The server's address serves a page, updated every second from `/metrics`, `/slots` and `/api/logs`: GPU load, power, VRAM and temperature,
RAM and disk, decode and prefill rates with 60 s charts, slots, the newest requests, and the console lines.

Three quiet figures sit in it, each from `/metrics`:

- `N chats cached · X GiB` at the right of the Speed footer: the conversations parked in RAM (`conversation`: `parked`,
  `bytes`, `evictions`, and the last restore's `restored` tokens and `restored_ms`, in the tooltip). The server reads them
  from the engine's `conversation cache:` lines and clears them when the engine unloads, sleeps or restarts. A model that
  prints no line when it parks (DeepSeek) shows them after its first restore, without evictions.
- `N requests served · M tokens written` under the Slots table (`totals`: requests, prompt, reused and written tokens, prompt
  and decode time since the server started; the rest in the tooltip).
- The header word reads `Thinking`, `Answering` or `Tool call` (`live.phase`) while exactly one request runs.

The log panel shows the engine's long cache lines short (`cache: restored 187k tokens in 912 ms`); the log and `/api/logs`
keep the raw line.

## Conversations on disk: `--conversation-cache-disk-mib`

Off at 0. With a budget, conversations of at least 8,192 tokens are written to `conversations` in the model's cache folder when they leave
RAM, a session, or at exit. Only the system prompt's and the last three turns' states are stored. Files are bound to the model and settings
they were made with, and checked by hash; a bad file is deleted. The folder is capped by the budget (least recently used first), and a
write always leaves 4 GiB of the volume free. After a restart, a prompt that starts with a stored conversation reads it back.

## Sleep: `--idle-sleep`

After the given seconds without requests, the engine frees its VRAM (the driver moves the GPU state to host memory). The process and its
RAM copy of the experts stay (a dense model has no cache to give back first: the driver moves all its GPU state, both cards' on two cards). The next request wakes it in seconds. Linux only. The server stays awake when the GPU state would not fit in
free RAM with 8 GiB to spare. `--idle-unload` ends the process instead.

## Park: give the memory back on demand

Parking ends the engine, so the model's VRAM, its pinned RAM and the vision encoder go back to the machine, while the
server keeps listening on its port. Use it before a game, a build or another model needs the memory, and unpark when
you are done:

```
basalt park              # waits for running requests (up to 600 s), then frees the memory
basalt unpark            # loads the model again and prints how long it took
basalt status            # loaded, parked or unloaded, and what the park freed
```

`--port`, `--host` and `--model` pick the server and model (8080 and the shown model by default), and `--api-key` (or
`BASALT_API_KEY`) is the server's key. Over HTTP the same calls are `POST /v1/park`, `POST /v1/unpark` and
`GET /v1/status`, with `Content-Type: application/json`:

| Call | Body | Answer |
| --- | --- | --- |
| `POST /v1/park` | `wait_s` (seconds to wait for running requests, default 600), `wake_on_request` (default false), `model` | `status: "parked"`, `freed_vram_mib`, `freed_ram_mib`, `waited_s` (for running requests), `unload_s`; 409 if requests still run after `wait_s` |
| `POST /v1/unpark` | `model` | `status: "loaded"`, `load_s`, `was_parked`, and the `/v1/status` fields |

- **While it waits:** a park lets running requests finish. New requests get a 503 from the moment it starts, so it can
  finish under steady traffic.
- **While parked:** requests get a 503 that names `/v1/unpark`, so nothing loads the model behind your back. With
  `wake_on_request: true` (`--wake-on-request`) the next request loads it instead and waits for the load.
- **Status:** `/v1/models` lists the model as `parked`, `/v1/status` and `/metrics` carry a `park` object, `/health`
  has `parked`, and the web page shows Parked.
- **`/v1/unload`** stays as it was: it refuses while a request runs, and the next request loads the model again.

On an RTX Spark N1X, where the GPU's share and the RAM are one memory, parking is the way to free both: `--idle-sleep`
is Linux only, and the experts do not fit in the RAM Windows sees, so there is no keep-in-RAM sleep to fall back on.
Measured there with Flash-Next UD-IQ3_XXS, 4 slots of 262,144 tokens, vision on: a park freed 54.0 GiB of VRAM and
9.2 GiB of RAM (available RAM went from 1.9 to 11.5 GB), and unpark loaded the model again in 47 to 49 s.

### For a coding agent

Paste this into the instructions of an agent that should manage the server:

```
A local Basalt server runs at http://127.0.0.1:8080 (model flash-next). It holds most of the GPU memory and some RAM.
- Before a job that needs that memory (a big build, a game, another model, a GPU benchmark), park it:
  basalt park        (or: curl -s -X POST http://127.0.0.1:8080/v1/park -H "Content-Type: application/json" -d "{}")
  It waits for running requests, then prints how much VRAM and RAM it freed.
- When the job is done, unpark it: basalt unpark   (or POST /v1/unpark the same way). Loading takes about a minute.
- Check with: basalt status   (or GET /v1/status: "park": {"parked": true/false}).
- While parked, requests to the server fail with HTTP 503 until you unpark. Never park while you yourself are
  waiting on an answer from this server.
```

## Memory floors

Basalt refuses settings that would leave the machine without memory, and never shrinks what you asked for:

- `--vram-reserve-mib` below 256 is refused on Windows and WSL2 (128 on Linux): less free VRAM makes the driver page GPU memory.
- `--ram-reserve-mib` (default 2048) is the RAM left free for the rest of the system. The engine allocates its host buffers
  first, or holds their RAM when it page-locks them later; the expert tiers then take the free RAM less the reserve and less
  the driver's tracking of the pages they pin (`RAM floor ...` in the start log). Flash-Next's copy and top-up also leave 2 GiB beside the reserve
  for the host memory the engine takes after they read the free RAM (CUDA graphs, the first request), so the free RAM settles
  above the guard, not on it. When some experts stay in the file, the
  tiers also leave the OS file cache they are read through a floor: one prompt chunk's file reads and two layers' share of
  those experts, at least 4 GiB. Programs left idle beside a small reserve may be swapped out.
- While serving, the RAM guard holds the reserve: below it, it parks conversations to disk or drops them. A request waits up to 30 s
  for RAM to return. A running request stops with an error only when RAM is critical (under 1 GiB free, or below the reserve under
  memory pressure). `--ram-reserve-mib 0` turns the guard off.
- Experts on the SSD give one warning, the same for every model: `N experts on SSD (X GiB) · free X GiB RAM`. The console
  repeats it and the stats page turns its Experts block amber.
- The disk tier keeps its floor a GiB above the reserve.
- `--resident-budget-gib` that would leave less than the floor is refused with the largest safe value.

## Vision: `--vision`

`--vision off | dynamic | cpu | <GPU number>` (config: `"vision"` in `server`). The encoder is Basalt's own, and all modes give bitwise
identical embeddings. All of them read the projector in place from the model file's `vision/mmproj` section. The text can still
differ between modes: the sidecar's VRAM cost shrinks the expert cache, and which experts run on the GPU or the CPU shifts the
last bits of the logits, so a greedy answer can fork after some tokens (`dynamic` does the same with a different cache size).

| Mode | Encoder runs | VRAM cost | Fresh-image TTFT (IQ3_S, 400 W): 1k / 3k / 4k image tokens |
| --- | --- | --- | --- |
| `off` | none | none | |
| GPU number | sidecar `bin/basalt-vision` on that card | about 2.2 GiB of its expert cache | 0.77 s / 1.4 s / 1.8 s |
| `dynamic` | inside the engine, on the main GPU | none at rest (0.85 GiB pinned RAM) | 0.77 s / 1.45 s / 1.8 s |
| `cpu` | sidecar on the CPU | none | about 6 s / 40 s / 70 s |

`dynamic` borrows the cache's last slots per image and refills them afterwards (about 70 ms), so the cache is identical after. Which
images a request may name: [image sources](configuration/image-sources.md). An image may not sit in a system prompt.

## Video

With image input on, Qwen3.8-Flash-Next and Qwen3.8-27B read video (DeepSeek does not). A user message names a video as it names an image, from
the same [sources](configuration/image-sources.md):

| API | Part |
| --- | --- |
| OpenAI chat | `{"type": "video_url", "video_url": {"url": "..."}}`; llama.cpp's `{"type": "input_video", "input_video": {"url": "..."}}` |
| Responses | `{"type": "input_video", "video_url": "..."}` |
| Anthropic | `{"type": "video", "source": {"type": "base64", "media_type": "video/mp4", "data": "..."}}`, or a `url` source |

Frames are sampled as the model's own processor samples them: 2 a second, 4 to 768, evenly spaced. A part may set `fps` (up to 60)
and `max_frames` (4 to 768). All frames are scaled to one size so the whole video fits `video-max-tokens` (default 8192 image
tokens), and each pair of frames is read as one picture with its time in the prompt. Audio and rotation metadata are not read: a
phone's portrait clip arrives sideways.

Decoding uses FFmpeg 6, 7, 8 or 9 from the machine ([platforms](platforms.md#ffmpeg-for-video)). At start the server prints
`video  on, FFmpeg 8 (...)`, or `video  off` with the reason, and then a video is refused with that reason. A video may be 1 GiB.

Qwen3.8-Flash-Next's frames decode on the encoder's GPU with NVDEC (H.264, HEVC, AV1, VP9 and the older codecs FFmpeg's NVDEC takes); a stream NVDEC
refuses decodes on the CPU, with the same pixels. Qwen3.8-27B's frames always decode on the CPU. With `dynamic` the expert cache lends NVDEC the memory for the decode when no
reply is running (tens of ms to lend and refill); beside a running reply the video decodes on the CPU, and the reply keeps going
until the frames are encoded. Another question about the same video, in the same chat or a new one, starts from the video
already read.

NVFP4 pack, `dynamic`, 400 W + 180 W, cold, time to the first token: a 30 s 1280x720 clip (8,202 prompt tokens) 2.7 s; a minute of
3840x2160 HEVC 5.2 s (decode 2.6 s, encode 0.3 s, prompt read 1.9 s); of 1920x1080 H.264 4.3 s. A new question on the same 30 s
clip: 0.4 s.
