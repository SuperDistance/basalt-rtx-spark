# Control vectors

`Qwen3.8-Flash-Next-refusal-projection.gguf` is Cudecnik's Qwen3.8-Flash-Next control vector
(huggingface.co/Cudecnik/Qwen3.8-Flash-Next-refusal-projection, revision 1886570, SHA-256 ef0724c5…312b), unchanged. It is a
per-layer refusal direction in llama.cpp's control-vector format, applied as a projection on layers 4 to 44
(`--control-vector FILE --control-vector-layer-range 4 44 --cvec-mode project`: `h -= (h.v) v`, with `v` of unit length).
It is under the Qwen Community License 1.0 (`LICENSE.qwen-community-1.0.txt`).

`Qwen4-35B-A3B-refusal-projection.gguf` is alesha-pro's Qwen4-35B-A3B control vector (`qwen4-35b-a3b-cvec-nht.gguf` in
huggingface.co/alesha-pro/Qwen4-35B-A3B-Uncensored-GGUF), unchanged. It holds directions for layers 1 to 39 and is
applied the same way on those layers (`--control-vector-layer-range 1 39 --cvec-mode project`). It is under the Apache
License 2.0 (`LICENSE.apache-2.0.txt`).

The release's `basalt_config.json` loads them and serves each model under two names: requests naming the uncensored name
run with the vector, requests naming the model's own name without it (the same text as without the vector).
