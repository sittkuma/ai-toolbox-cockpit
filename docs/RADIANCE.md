# Radiance on R9700

Select **AMD Radeon AI PRO R9700 → Radiance** in Toolboxes and download or update its image: the official Radiance 2.11.0 server image `docker.io/stilldeadcode/radiance:2.11.0` with ROCm 10.1. It serves every model and both fleets below. The image has no shell, so Cockpit writes each server's Radiance YAML configuration to `~/.config/ai-toolbox-cockpit/radiance/radiance.yaml` and mounts it read-only; the confirmation shows the configuration and the command.

## Model

Eight models are available:

- **Qwen3.8-Flash-Next IQR-V4** on four R9700 GPUs, with exact inter-GPU transport, i8 KV cache and native MTP speculative decoding.
- **Qwen4-35B-A3B IQ8R** on two R9700 GPUs, with i8 KV cache and DFlash2 speculative decoding. See [Qwen4-35B-A3B IQ8R on two R9700s](#qwen4-35b-a3b-iq8r-on-two-r9700s).
- **Swift-Qwen4-35B-A3B IQ8R**, a Qwen4-35B-A3B fine-tune that spends fewer thinking tokens, with the same two-GPU profile. See [Swift-Qwen4-35B-A3B IQ8R on two R9700s](#swift-qwen4-35b-a3b-iq8r-on-two-r9700s).
- **Qwen3.8-27B IQ8R** on two R9700 GPUs, with i8 KV cache and DFlash2 speculative decoding. See [Qwen3.8-27B IQ8R on two R9700s](#qwen38-27b-iq8r-on-two-r9700s).
- **MiniCPM5-2B IQ8R** on two R9700 GPUs, with i8 KV cache and DSpark speculative decoding. See [MiniCPM5-2B IQ8R on two R9700s](#minicpm5-2b-iq8r-on-two-r9700s).
- **Qwen3-Embedding-4B** and **Qwen3-Reranker-4B** on one R9700 GPU each. See [Qwen3 embedder and reranker](#qwen3-embedder-and-reranker).
- **Muse Glimmer 1.5 30B IQ8R** on two R9700 GPUs, with i8 KV cache, DFlash2 speculative decoding and image input. See [Muse Glimmer 1.5 30B IQ8R on two R9700s](#muse-glimmer-15-30b-iq8r-on-two-r9700s).

Server Mode can also run several of these models in one Radiance process. **Served models** offers two fleets that differ only in the always-loaded chat model: [Muse Glimmer 1.5](#fleet-muse-glimmer-15-minicpm5-2b-embedder-and-reranker) or [Swift-Qwen4-35B-A3B](#fleet-swift-qwen4-35b-a3b-minicpm5-2b-embedder-and-reranker).

| Artifact | Download | Pinned revision |
| --- | ---: | --- |
| [qwen3.8-next-flash-iqr-v4.rad](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) | 121,678,372,864 bytes | `679c943216e5a33da5f458b5da378586219e874b` |
| [qwen4-35b-a3b-iq8r-df2.rad](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn) | 58,201,735,168 bytes | `7e3f4bfd8a54687af4be6066ee30508b51b7e84b` |
| [swift-qwen4-35b-a3b-iq8r-v4-df2.rad](https://huggingface.co/davetha/Swift-Qwen4-35B-A3B-Radiance-IQ8R-V4-DFlash2) | 58,201,735,168 bytes | `292e5e6cc7f5561f85ebaec0073bf150328f2164` |
| [qwen3.8-27b-iq8r-dflash.rad](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash) | 30,876,340,224 bytes | `c127a34140e4cbc5c7c1a1925810f323b3f10920` |
| [minicpm5-2b-iq8r.rad](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r) | 3,267,162,112 bytes | `5fdbcc99560829da68659bf4fa6cbf1f356ccfc1` |
| [Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) checkpoint, 14 files | 8,059,521,975 bytes | `5cf2132abc99cad020ac570b19d031efec650f2b` |
| [Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B) checkpoint, 17 files | 8,059,548,421 bytes | `22e683669bc0f0bd69640a1354a6d0aebcfeede5` |
| [Muse-Glimmer-1.5-30B-IQ8R.rad](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance) | 36,547,170,304 bytes | `dc1fe61cf34d65a9d997602ff489d0d9d219d5a1` |

The `.rad` file includes the tokenizer, draft tensors and vision tower. Model Manager downloads into `~/models/radiance`; **Download / Repair** uses the saved Hugging Face authentication and **Scan Local** checks the complete file size. Acquisition integrity comes from the Hugging Face client. A complete file can also sit directly in the selected models directory.

## Serving profiles

Qwen3.8-Flash-Next IQR-V4:

| Profile | Context tokens | Concurrent requests | Placement |
| --- | ---: | ---: | --- |
| 256K, disk n-grams | 262,144 | 1 by default; up to 16 | GPU expert weights, disk n-grams, 144 host-memory recurrent snapshots |
| 256K, RAM n-grams | 262,144 | 1 by default; up to 16 | GPU expert weights and embeddings, RAM n-grams, 48 tip-only recurrent snapshots |
| 1M, one request | 1,000,000 | 1 configured slot | GPU expert weights, disk n-grams, 144 host-memory recurrent snapshots, YaRN `4:262144` |

The disk profile reserves about 15.93 GiB of host memory for recurrent snapshots. It left approximately 37 GiB available on the tested 64 GB host. The model file's download size is not its VRAM requirement. The RAM profile holds about 47.7 GiB of n-grams and 5.31 GiB of snapshots in host memory; measured available memory fell to about 1 GiB. Choose disk n-grams if other applications need that RAM.

With MTP3 and 16 configured slots, the native profile retained all histories across the complete 0–64K speed curves at 1, 4, 8, 10 and 16 simultaneous requests. At 64K, four requests reached 459 aggregate generation tokens/s, eight reached 523 and sixteen reached 574. Both prompt-processing and generation curves are documented in the [R9700 toolbox guide](https://github.com/kyuz0/amd-r9700-ai-toolboxes/blob/main/docs/radiance-rocm-10.1.md).

Full-window capacity differs from those speed curves. At 262,144 tokens per session, four active sessions retained all history; eight, ten and sixteen completed with substantial recomputation and longer waits. Five through seven active sessions have not been tested. Keep the native profile's 16 configured slots when reproducing its cache allocation; the number of active requests is controlled by clients.

The single-user profile processed 999,744 input tokens and generated 256 output tokens using the model owner's [documented YaRN extension](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md). This demonstrates input capacity, not million-token answer quality or concurrent 1M sessions.

The RAM profile was faster on the measured 0–64K curves. At 64K, aggregate prompt processing / generation reached 7,238 / 332 tokens/s for one request, 7,043 / 523 for four, 7,052 / 546 for eight, 7,092 / 561 for ten and 7,101 / 588 for sixteen. It retained every measured history through 64K. At the full native window, four active sessions retained all history, but eight retained only four histories per batch and reached a 139-second longest first-token wait, compared with 106 seconds for disk. These profiles differ in snapshot policy and embedding placement as well as n-grams.

## Start and stop

Choose the model and **Serving profile** in Server Mode. **Concurrent requests** defaults to one; increase it when serving multiple clients. **Context tokens** includes prompt and generated tokens. **Context scaling** is `none` for native context and `yarn:4:262144` for the tested extension. **Profile default** restores the selected profile's value; explicit saved values are preserved.

**Speculative decoding** offers **Disabled** and **MTP**. MTP defaults to three **Draft tokens**; **Model default** restores that value. Choose **Image input** and **Thinking effort** for the intended workload. The measured text recipes kept the vision tower enabled.

**Start Radiance** shows the complete command for review, mounts the selected model file read-only and binds the API to loopback by default. Ctrl+C stops the foreground server and returns to Cockpit. API endpoints include `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/tokenize` and `/metrics`.

The [R9700 toolbox guide](https://github.com/kyuz0/amd-r9700-ai-toolboxes/blob/main/docs/radiance-rocm-10.1.md) provides the exact source revision, launch examples, paired performance measurements and build workflow.

The API model ID for the IQR-V4 profiles is `radiance-qwen38-flash-iqrv4-679c9432`.

## Qwen3.8-27B IQ8R on two R9700s

The [IQ8R DFlash2 container](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash/blob/c127a34140e4cbc5c7c1a1925810f323b3f10920/README.md) has an int8 W8A8 trunk, a bundled DFlash2 drafter and the vision tower. It needs a Radiance build newer than 1.17.0; the `radiance-rocm-10.1` image (Radiance 2.1.0) qualifies. Select it in Server Mode as **Qwen3.8-27B IQ8R**.

| Profile | Context tokens | Concurrent requests | Placement |
| --- | ---: | ---: | --- |
| 2 R9700 GPUs · 256K · low host RAM | 256,000 | 2 by default; up to 8 | Weights, embeddings, vision tower and i8 KV cache in GPU memory |

The model owner publishes 262,144 trained tokens and reports testing 200K context with eight sequences, DFlash2 and the i8 cache on two R9700s. The profile's 256,000-token default and two configured slots follow this project's requested configuration and have not been tested by Cockpit. Larger explicit values are passed to Radiance unchanged.

To keep host memory low, the profile places token embeddings and the vision tower in GPU memory, keeps 160 MiB of GPU headroom and sets a 600-second load timeout. No n-gram table or host checkpoint budget is configured.

**Draft tokens** defaults to `auto`, which lets Radiance choose the drafter depth. Enter 1–16 to set it, or choose **Disabled** under **Speculative decoding**.

**API key** set to **From RADIANCE_API_KEY** passes the variable into the container and adds `api-key-env: RADIANCE_API_KEY` to the configuration. Export the variable before starting Cockpit. The key value does not appear in the command.

Cockpit writes this configuration to `~/.config/ai-toolbox-cockpit/radiance/radiance.yaml`, mounts it read-only at `/etc/radiance/radiance.yaml` and starts `radiance --config /etc/radiance/radiance.yaml`. The confirmation shows the configuration and the command:

```yaml
server:
  host: 0.0.0.0
  port: 18890
  api-key-env: RADIANCE_API_KEY
memory:
  gpu-headroom-mib: 160
scheduler:
  load-timeout: 600s
models:
  qwen3.8-27b:
    model: /models/qwen3.8-27b-iq8r-dflash.rad
    tp: 2
    max-num-seqs: 2
    max-model-len: 256000
    kv-cache-dtype: i8
    embedding-placement: vram
    vision-tower-placement: vram
    max-num-batched-tokens: 2048
```

To launch without Cockpit, save the configuration above as `radiance.yaml`. Remove the `api-key-env` line if you do not use an API key. Then run:

```bash
MODEL="$HOME/models/radiance/qwen38-27b-iq8r-dflash-c127a341/qwen3.8-27b-iq8r-dflash.rad"
podman run --rm -it --init --name radiance-server \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined --security-opt label=disable --userns=keep-id \
  -p 127.0.0.1:18890:18890 \
  -v "$MODEL:/models/qwen3.8-27b-iq8r-dflash.rad:ro" \
  -v "$PWD/radiance.yaml:/etc/radiance/radiance.yaml:ro" \
  -e RADIANCE_API_KEY \
  --entrypoint radiance docker.io/stilldeadcode/radiance:2.11.0 \
  --config /etc/radiance/radiance.yaml
```

The API model ID is `qwen3.8-27b`.

## MiniCPM5-2B IQ8R on two R9700s

The [MiniCPM5-2B IQ8R container](https://huggingface.co/StillDeadcode/minicpm5-2b-iq8r/blob/5fdbcc99560829da68659bf4fa6cbf1f356ccfc1/README.md) is a 2.5B-parameter text model with an int8 W8A8 trunk and a bundled DSpark drafter. It needs a Radiance build newer than 1.17.0; the `radiance-rocm-10.1` image (Radiance 2.1.0) qualifies. Select it in Server Mode as **MiniCPM5-2B IQ8R**.

| Profile | Context tokens | Concurrent requests | Placement |
| --- | ---: | ---: | --- |
| 2 R9700 GPUs · 128K · low host RAM | 131,072 | 2 by default; up to 8 | Weights, embeddings and i8 KV cache in GPU memory |

The model owner publishes 131,072 trained tokens and reports building and testing the container on one and two R9700s; the published speed figures are for one card. Cockpit offers only the two-GPU layout for this model. The profile has not been tested by Cockpit. Larger explicit context values are passed to Radiance unchanged.

The profile uses the same host-memory settings as Qwen3.8-27B IQ8R: embeddings in GPU memory, 160 MiB GPU headroom and a 600-second load timeout. The model has no vision tower, so **Image input** is disabled. **Draft tokens** defaults to `auto`; enter 1–16 to set it, or choose **Disabled** under **Speculative decoding**. **API key** works as described for Qwen3.8-27B IQ8R.

Generated configuration:

```yaml
server:
  host: 0.0.0.0
  port: 18890
memory:
  gpu-headroom-mib: 160
scheduler:
  load-timeout: 600s
models:
  minicpm5-2b:
    model: /models/minicpm5-2b-iq8r.rad
    tp: 2
    max-num-seqs: 2
    max-model-len: 131072
    kv-cache-dtype: i8
    embedding-placement: vram
    max-num-batched-tokens: 2048
```

To launch it without Cockpit, use the Qwen3.8-27B manual command with `MODEL` set to `$HOME/models/radiance/minicpm5-2b-iq8r-5fdbcc99/minicpm5-2b-iq8r.rad` and the mount target `/models/minicpm5-2b-iq8r.rad`.

The API model ID is `minicpm5-2b`.

## Qwen3 embedder and reranker

[Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B/blob/5cf2132abc99cad020ac570b19d031efec650f2b/README.md) and [Qwen3-Reranker-4B](https://huggingface.co/Qwen/Qwen3-Reranker-4B/blob/22e683669bc0f0bd69640a1354a6d0aebcfeede5/README.md) are served from their Hugging Face checkpoints; Radiance has no `.rad` conversion for them. **Download / Repair** fetches every file of the pinned revision into its own folder, and **Scan Local** checks each file's size. Radiance supports these models from 2.4.0; the **Radiance** toolbox provides 2.11.0.

| Model | API | Profile | Input tokens | Concurrent requests |
| --- | --- | --- | ---: | ---: |
| Qwen3-Embedding-4B | `/v1/embeddings` | 1 R9700 GPU · 32K input | 32,768 | 8 by default; up to 16 |
| Qwen3-Reranker-4B | `/v1/rerank` | 1 R9700 GPU · 32K input | 32,768 | 8 by default; up to 16 |

The model owner publishes a 32K context for both. The profiles set `max-num-batched-tokens: 8192`; raise it for single inputs longer than 8,192 tokens. Speculative decoding, thinking effort and image input do not apply. API model IDs are `qwen3-embedding-4b` and `qwen3-reranker-4b`. Neither profile has been tested by Cockpit.

## Qwen4-35B-A3B IQ8R on two R9700s

[StillDeadcode's Qwen4-35B-A3B IQ8R + DFlash2 container](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn/blob/7e3f4bfd8a54687af4be6066ee30508b51b7e84b/README.md) holds the 256-expert MoE with every trunk linear and routed expert as rotated int8, the RadixArk DFlash2 drafter, the bf16 vision tower and the 19.07 GiB PLE n-gram table. It needs Radiance 2.5.0 or later; the **Radiance** toolbox provides 2.11.0. Radiance's [Qwen4-35B notes](https://codeberg.org/StillDeadcode/radiance/src/tag/v2.5.0/docs/QWEN4-35B.md) link this container as the pre-built data-free IQ8R export.

In Models and Server Mode this entry is **Qwen4-35B-A3B IQ8R-RTN · R9700 low host RAM**. It shares the downloaded file and folder with **Qwen4-35B-A3B IQ8R-RTN · R9700**, which offers one-, two- and four-GPU profiles at native 1M context; download the file once for both.

| Profile | Context tokens | Concurrent requests | Placement |
| --- | ---: | ---: | --- |
| 2 R9700 GPUs · 512K · low host RAM | 524,288 | 2 by default; up to 16 | Weights, drafter, embeddings, vision tower and i8 KV cache in GPU memory; n-gram table read from disk; 32 checkpoint slots |

Qwen publishes a native context of 1,048,576 tokens for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/849378c8db0d4537b7c6731738147378729d8920/README.md); the container owner's example serves 200,000 tokens with 16 sequences and 32 checkpoint slots on two R9700s. The 524,288-token default and two configured requests have not been tested by Cockpit. Larger explicit values are passed to Radiance unchanged.

Only 10 of the 40 layers keep a full-attention KV cache, with two KV heads. Estimated from the model configuration rather than measured: one 512K sequence needs about 2.7 GiB per card with the i8 cache, including the sparse-attention index, and the model's weights, drafter and vision tower about 17.6 GiB per card. Reading the n-gram table from disk keeps it out of host RAM; keep the model file on an NVMe drive.

The API model ID is `qwen4-35b-a3b`.

## Swift-Qwen4-35B-A3B IQ8R on two R9700s

[davetha's Swift-Qwen4-35B-A3B IQ8R-V4 + DFlash2 container](https://huggingface.co/davetha/Swift-Qwen4-35B-A3B-Radiance-IQ8R-V4-DFlash2/blob/292e5e6cc7f5561f85ebaec0073bf150328f2164/README.md) converts [UkisAI's Swift-Qwen4-35B-A3B](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B/blob/1b5a2e9eaf9d57d36a89038e9dfcf17cf603e10f/README.md), a fine-tune of Qwen4-35B-A3B trained to spend fewer thinking tokens. UkisAI reports 26–48% fewer mean thinking tokens across its benchmarks, with equal or higher scores on most of them; these are the model owner's measurements. Only attention and delta-net projections and the MTP head differ from stock Qwen4-35B-A3B; experts, n-gram table, embeddings, tokenizer and chat template are unchanged. The container uses RadixArk's DFlash2 drafter, trained on stock Qwen4-35B-A3B.

In Models and Server Mode this entry is **Swift-Qwen4-35B-A3B IQ8R · R9700 low host RAM**. The file has the same size and layout as the stock Qwen4-35B-A3B IQ8R file, and the entry uses the same two-GPU low host RAM profile: 524,288 tokens, two concurrent requests, n-gram table read from disk, embeddings and vision tower in GPU memory and 32 checkpoint slots. The publisher tested it on two R9700s with Radiance 2.6.0, including a 73K-token needle; the 524,288-token default has not been tested. The API model ID is `swift-qwen4-35b-a3b`.

## Muse Glimmer 1.5 30B IQ8R on two R9700s

[Danielkgr's Muse Glimmer 1.5 30B IQ8R container](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance/blob/dc1fe61cf34d65a9d997602ff489d0d9d219d5a1/README.md) is an independent conversion of Meta's [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa) with the [DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c), the tokenizer and the BF16 vision tower in one file. The publisher tested it on Radiance 2.10.0; the **Radiance** toolbox provides 2.11.0. Check the download against the publisher's `SHA256SUMS` if you want more than the size check.

| Profile | Context tokens | Concurrent requests | Placement |
| --- | ---: | ---: | --- |
| 2 R9700 GPUs · 256K | 262,144 | 8 by default; up to 16 | Weights, drafter and i8 KV cache in GPU memory; up to 4 GiB of prompt prefixes in host RAM; 32 checkpoint slots |

Meta publishes a context of 1M+ tokens. The publisher ran Radiance 2.10.0 with TP2, i8 KV, 262,144 tokens, eight slots, 2,048-token batches, 256 MiB GPU headroom and a DFlash2 proposal limit of 15. Peak VRAM was about 26.3 GiB per card, and a 254,305-token retrieval prompt returned all three keyed facts. The profile uses those settings; **Draft tokens** defaults to 15. Cockpit has not tested this model, and larger explicit context values are passed to Radiance unchanged.

Two other publishers report that Meta's chat template needs an adapted copy on Radiance 2.9 and 2.10.1. If Radiance rejects the template at startup, the log names it.

With eight slots it peaked at about 26 GiB per card. In the fleet below it runs with two requests so the embedder and reranker fit beside it.

The API model ID is `muse-glimmer-1.5-30b`.

## Fleet: Muse Glimmer 1.5, MiniCPM5-2B, embedder and reranker

In Server Mode, set **Served models** to **Muse Glimmer 1.5 + MiniCPM5-2B + Qwen3 embedder and reranker**. Download all four models in Models first. The fleet uses the **Radiance** toolbox; Radiance routes each request by its `model` field on one API port.

| Model | GPUs | Loading | Context tokens | Concurrent requests |
| --- | --- | --- | ---: | ---: |
| `muse-glimmer-1.5-30b` | 0 + 1 | Always loaded (`pin: true`) | 1,048,576 | 2 |
| `minicpm5-2b` | 0 + 1 | On request; unloads after 15 minutes idle | 32,768 | 2 |
| `qwen3-embedding-4b` | 0 | On request; unloads after 15 minutes idle | 32,768 | 8 |
| `qwen3-reranker-4b` | 1 | On request; unloads after 15 minutes idle | 32,768 | 8 |

The **Muse Glimmer context**, **MiniCPM5-2B context**, **Embedder context** and **Reranker context** fields start at these values. Cockpit saves your entries and passes larger values to Radiance unchanged. **30B concurrent requests** sets the Muse Glimmer 1.5 request limit (1–16). Muse Glimmer uses the profile's 15 DFlash2 draft tokens.

Pinned models load before Radiance accepts requests and are never evicted, whatever their priority. All four models share one priority. When a load needs GPU memory, Radiance first takes back flexible cache from models of equal or lower priority, then unloads idle models of equal or lower priority. A request for the embedder or reranker can therefore unload MiniCPM5-2B from both GPUs and load the embedder on GPU 0 and the reranker on GPU 1; a MiniCPM5-2B request can unload them in turn. Unloaded models are not kept in host RAM (`park: {ram: never}`), so loading one again reads it from disk.

Muse Glimmer 1.5 is guaranteed the cache for one 1M sequence. The second request's cache is flexible: Radiance grows it into free GPU memory and gives back its unused part, and its cached prompt prefixes, when another model loads. Running Muse Glimmer requests are not interrupted, so with two long requests in progress a retrieval model may wait for room, up to the 600-second load timeout. Set **30B concurrent requests** to 1 to keep that memory free.

The 1,048,576-token default follows Muse Glimmer's 1M+ published context and its `max_position_embeddings`; it has not been tested. The publisher's tested limit is 262,144 tokens, and the single-model profile keeps that default.

Estimated GPU memory per card, from the model configuration rather than measurements: only 13 of Muse Glimmer's 52 layers keep a full-length KV cache (the other 39 use a 2,048-token window), so the i8 cache needs about 3.3 GiB per card for each 1M sequence. With about 17.7 GiB of weights, drafter and vision tower per card, one full 1M request uses about 22 GiB per card and two about 25.3 GiB. One full-length request and a retrieval model (about 8.5 GiB) fit on a card together, with little to spare; the second request's cache is given back while a retrieval model is loaded. MiniCPM5-2B at 32K uses about 2.5 GiB. Shorter requests use correspondingly less cache.

Generated configuration:

```yaml
server:
  host: 0.0.0.0
  port: 18890
  api-key-env: RADIANCE_API_KEY
memory:
  gpu-headroom-mib: 160
scheduler:
  load-timeout: 600s
models:
  muse-glimmer-1.5-30b:
    model: /models/Muse-Glimmer-1.5-30B-IQ8R.rad
    tp: 2
    pin: true
    priority: 10
    max-num-seqs: 2
    max-model-len: 1048576
    kv-cache-dtype: i8
    checkpoint-slots: 32
    prefix-cache-mib: 4096
    max-num-batched-tokens: 2048
    num-speculative-tokens: 15
  minicpm5-2b:
    model: /models/minicpm5-2b-iq8r.rad
    tp: 2
    priority: 10
    ttl: 15m
    park:
      ram: never
    max-num-seqs: 2
    max-model-len: 32768
    kv-cache-dtype: i8
    embedding-placement: vram
    max-num-batched-tokens: 2048
  qwen3-embedding-4b:
    model: /models/qwen3-embedding-4b-5cf2132a
    tp: 1
    cards: [0]
    priority: 10
    ttl: 15m
    park:
      ram: never
    max-num-seqs: 8
    max-model-len: 32768
    max-num-batched-tokens: 8192
  qwen3-reranker-4b:
    model: /models/qwen3-reranker-4b-22e68366
    tp: 1
    cards: [1]
    priority: 10
    ttl: 15m
    park:
      ram: never
    max-num-seqs: 8
    max-model-len: 32768
    max-num-batched-tokens: 8192
```

Without **API key**, the `api-key-env` line is omitted. To launch it without Cockpit, save the configuration as `radiance.yaml` and run:

```bash
M="$HOME/models/radiance"
podman run --rm -it --init --name radiance-server \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined --security-opt label=disable --userns=keep-id \
  -p 127.0.0.1:18890:18890 \
  -v "$M/muse-glimmer-1.5-30b-iq8r-dc1fe61c/Muse-Glimmer-1.5-30B-IQ8R.rad:/models/Muse-Glimmer-1.5-30B-IQ8R.rad:ro" \
  -v "$M/minicpm5-2b-iq8r-5fdbcc99/minicpm5-2b-iq8r.rad:/models/minicpm5-2b-iq8r.rad:ro" \
  -v "$M/qwen3-embedding-4b-5cf2132a:/models/qwen3-embedding-4b-5cf2132a:ro" \
  -v "$M/qwen3-reranker-4b-22e68366:/models/qwen3-reranker-4b-22e68366:ro" \
  -v "$PWD/radiance.yaml:/etc/radiance/radiance.yaml:ro" \
  -e RADIANCE_API_KEY \
  --entrypoint radiance docker.io/stilldeadcode/radiance:2.11.0 \
  --config /etc/radiance/radiance.yaml
```

`GET /admin/fleet` shows which models are loaded. The fleet keys follow Radiance's [multi-model documentation](https://codeberg.org/StillDeadcode/radiance/src/branch/main/docs/MULTIMODEL.md) and configuration parser. This combination has not been tested by Cockpit.

To see how two Muse Glimmer requests share the GPUs with the other models, watch the card ledger and GPU memory while sending requests:

```bash
watch -n 2 'curl -s http://127.0.0.1:18890/admin/fleet -H "Authorization: Bearer $RADIANCE_API_KEY" | jq .'
```

```bash
watch -n 2 rocm-smi --showmeminfo vram
```

## Fleet: Swift-Qwen4-35B-A3B, MiniCPM5-2B, embedder and reranker

This fleet is the [Muse Glimmer 1.5 fleet](#fleet-muse-glimmer-15-minicpm5-2b-embedder-and-reranker) with Swift-Qwen4-35B-A3B as the always-loaded model. In Server Mode, set **Served models** to **Swift-Qwen4-35B-A3B + MiniCPM5-2B + Qwen3 embedder and reranker**. Download all four models in Models first. The fleet uses the **Radiance** toolbox; Radiance routes each request by its `model` field on one API port.

| Model | GPUs | Loading | Context tokens | Concurrent requests |
| --- | --- | --- | ---: | ---: |
| `swift-qwen4-35b-a3b` | 0 + 1 | Always loaded (`pin: true`) | 524,288 | 2 |
| `minicpm5-2b` | 0 + 1 | On request; unloads after 15 minutes idle | 32,768 | 2 |
| `qwen3-embedding-4b` | 0 | On request; unloads after 15 minutes idle | 32,768 | 8 |
| `qwen3-reranker-4b` | 1 | On request; unloads after 15 minutes idle | 32,768 | 8 |

The **Swift Qwen4 context**, **MiniCPM5-2B context**, **Embedder context** and **Reranker context** fields start at these values. Cockpit saves your entries and passes larger values to Radiance unchanged. **35B concurrent requests** sets the Swift-Qwen4-35B-A3B request limit (1–16).

Pinned models load before Radiance accepts requests and are never evicted, whatever their priority. All four models share one priority. When a load needs GPU memory, Radiance first takes back flexible cache from models of equal or lower priority, then unloads idle models of equal or lower priority. A request for the embedder or reranker can therefore unload MiniCPM5-2B from both GPUs and load the embedder on GPU 0 and the reranker on GPU 1; a MiniCPM5-2B request can unload them in turn. Unloaded models are not kept in host RAM (`park: {ram: never}`), so loading one again reads it from disk.

Swift-Qwen4-35B-A3B is guaranteed the cache for one 512K sequence. The second request's cache is flexible: Radiance grows it into free GPU memory and gives back its unused part, and its cached prompt prefixes, when another model loads. Running Swift-Qwen4-35B-A3B requests are not interrupted, so with two long requests in progress a retrieval model may wait for room, up to the 600-second load timeout. Set **35B concurrent requests** to 1 to keep that memory free.

Estimated GPU memory per card, from the model configurations rather than measurements: Swift-Qwen4-35B-A3B uses about 21.5 GiB with one full 512K sequence and about 24 GiB with two; each 4B retrieval model about 8.5 GiB; MiniCPM5-2B at 32K about 2.5 GiB. One full-length request and a retrieval model fit on a card together; two full-length requests and a retrieval model do not, so the second request's cache is given back while a retrieval model is loaded. Shorter requests use correspondingly less cache.

Generated configuration:

```yaml
server:
  host: 0.0.0.0
  port: 18890
  api-key-env: RADIANCE_API_KEY
memory:
  gpu-headroom-mib: 160
scheduler:
  load-timeout: 600s
models:
  swift-qwen4-35b-a3b:
    model: /models/swift-qwen4-35b-a3b-iq8r-v4-df2.rad
    tp: 2
    pin: true
    priority: 10
    max-num-seqs: 2
    max-model-len: 524288
    kv-cache-dtype: i8
    ngram-placement: disk
    checkpoint-slots: 32
    embedding-placement: vram
    vision-tower-placement: vram
    max-num-batched-tokens: 2048
  minicpm5-2b:
    model: /models/minicpm5-2b-iq8r.rad
    tp: 2
    priority: 10
    ttl: 15m
    park:
      ram: never
    max-num-seqs: 2
    max-model-len: 32768
    kv-cache-dtype: i8
    embedding-placement: vram
    max-num-batched-tokens: 2048
  qwen3-embedding-4b:
    model: /models/qwen3-embedding-4b-5cf2132a
    tp: 1
    cards: [0]
    priority: 10
    ttl: 15m
    park:
      ram: never
    max-num-seqs: 8
    max-model-len: 32768
    max-num-batched-tokens: 8192
  qwen3-reranker-4b:
    model: /models/qwen3-reranker-4b-22e68366
    tp: 1
    cards: [1]
    priority: 10
    ttl: 15m
    park:
      ram: never
    max-num-seqs: 8
    max-model-len: 32768
    max-num-batched-tokens: 8192
```

Without **API key**, the `api-key-env` line is omitted. To launch it without Cockpit, save the configuration as `radiance.yaml` and run:

```bash
M="$HOME/models/radiance"
podman run --rm -it --init --name radiance-server \
  --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined --security-opt label=disable --userns=keep-id \
  -p 127.0.0.1:18890:18890 \
  -v "$M/swift-qwen4-35b-a3b-iq8r-df2-292e5e6c/swift-qwen4-35b-a3b-iq8r-v4-df2.rad:/models/swift-qwen4-35b-a3b-iq8r-v4-df2.rad:ro" \
  -v "$M/minicpm5-2b-iq8r-5fdbcc99/minicpm5-2b-iq8r.rad:/models/minicpm5-2b-iq8r.rad:ro" \
  -v "$M/qwen3-embedding-4b-5cf2132a:/models/qwen3-embedding-4b-5cf2132a:ro" \
  -v "$M/qwen3-reranker-4b-22e68366:/models/qwen3-reranker-4b-22e68366:ro" \
  -v "$PWD/radiance.yaml:/etc/radiance/radiance.yaml:ro" \
  -e RADIANCE_API_KEY \
  --entrypoint radiance docker.io/stilldeadcode/radiance:2.11.0 \
  --config /etc/radiance/radiance.yaml
```

`GET /admin/fleet` shows which models are loaded. The fleet keys follow Radiance's [multi-model documentation](https://codeberg.org/StillDeadcode/radiance/src/tag/v2.5.0/docs/MULTIMODEL.md) and configuration parser. This combination has not been tested by Cockpit.

To see how two Swift-Qwen4 requests share the GPUs with the other models, watch the card ledger and GPU memory while sending requests:

```bash
watch -n 2 'curl -s http://127.0.0.1:18890/admin/fleet -H "Authorization: Bearer $RADIANCE_API_KEY" | jq .'
```

```bash
watch -n 2 rocm-smi --showmeminfo vram
```

## Run as a user service

**Install user service**, beside **Start Radiance**, installs the current selection (a single model or one of the fleets) as the systemd user service `radiance-cockpit.service`. Installing another selection replaces the previous one. The confirmation shows every file and the unit before anything is written:

| File | Content |
| --- | --- |
| `~/.config/systemd/user/radiance-cockpit.service` | The reviewed container command, without the interactive terminal, in a container named `radiance-cockpit-service` |
| `~/.config/ai-toolbox-cockpit/radiance/service.yaml` | The service's own copy of the Radiance configuration |
| `~/.config/ai-toolbox-cockpit/radiance/service.env` | `RADIANCE_API_KEY`, only when **API key** is **From RADIANCE_API_KEY**; readable only by you (mode 600) |

Cockpit then runs `systemctl --user daemon-reload`, `systemctl --user enable radiance-cockpit.service` and `systemctl --user restart radiance-cockpit.service`. The service restarts after a failure and starts again when you log in. To start it at boot before anyone logs in:

```bash
loginctl enable-linger "$USER"
```

Check and follow it:

```bash
systemctl --user status radiance-cockpit.service
```

```bash
journalctl --user -u radiance-cockpit.service -f
```

To change the service, adjust the settings in Server Mode and press **Install user service** again; it replaces the files and restarts the service. **Start Radiance** keeps its own configuration file and container name, but uses the same port: stop the service first.

```bash
systemctl --user stop radiance-cockpit.service
```

To remove the service:

```bash
systemctl --user disable --now radiance-cockpit.service
```

```bash
rm ~/.config/systemd/user/radiance-cockpit.service ~/.config/ai-toolbox-cockpit/radiance/service.env && systemctl --user daemon-reload
```

