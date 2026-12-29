---
title: "The Dictionary Is Half the Download: weighing Tencent's Hy4.1 Flash open weights"
date: 2026-12-28 00:00:00 +0300
categories: [AI Engineering, ML Ops]
tags: [open weights, mixture of experts, quantization, engram, memory budget, serving, licence, tencent]
image:
  path: /assets/img/cover-dictionary-half-the-download.webp
  alt: "A 440.53 GB bar split into a 297.16 GB expert block and a 126.72 GB Engram block, beside a 215.39 GB bar whose Engram block is unchanged"
---

> **The short version**
> On 24 December Tencent's Hy Team published open weights for Hy4.1 flash: a 220-billion-parameter mixture of experts with a 1,048,576-token context that activates about 12 billion parameters per token. The BF16 checkpoint is 440.53 GB in 132 shards. The INT4 checkpoint is 215.39 GB, not the ~110 GB that "4-bit" suggests, and reading every shard header shows why. Four Engram hash tables hold 63.36 billion of the parameters and 126.72 GB of the file: 58.8% of the INT4 download and 28.8% of the BF16 one. They ship at bfloat16 in both checkpoints. The rest quantises exactly as advertised, the smallest community quant is 126.10 GB, and the four tables are byte-identical in all of them.
{: .prompt-info }

Open weights announcements answer the question nobody asked, how many parameters, and leave open the one that decides a deployment: how much memory. The Hy4.1 flash card gives 220B total and 12B active per token, both of which describe arithmetic per token. What an operator has to buy is storage.

So this post weighs the release rather than reading it. Every safetensors shard starts with a JSON header listing each tensor's dtype, shape and byte offsets, and HTTP range requests fetch that header without the weights. Two checkpoints, 264 requests, about 70 seconds, and the sums reconcile to the byte with the totals Hugging Face reports for the files.

The result is good news with a condition. This is a large, usable open release from a lab outside the United States and Europe, with a licence that permits commercial use below two thresholds and serving images published the same day. Its cheapest deployment is 126 GB, not 12. A team that plans against "12B active" will size the wrong machine.

## What shipped, and when the files appeared

Three independent write-ups date the release to 24 December: Pandaily (published 25 December), OrcaRouter and Montuori's deployment write-up all give that date. The repositories tell a slightly earlier story.

| Artifact | What it holds | Size | Repository created |
|---|---|---|---|
| `tencent/Hy4.1-flash` | BF16 instruct weights, 1,968 tensors, 132 shards | 440.53 GB | 22 December, 12:27 UTC |
| `tencent/Hy4.1-flash-INT4` | mixed-precision int4/fp8, 2,213 tensors, 132 shards | 215.39 GB | 22 December, 12:28 UTC |
| `AngelSlim/Hy4.1-flash-GGUF` | four community quant levels, two shards each | 126.10 to 168.35 GB | 24 December, 06:17 UTC |
| `vllm/vllm-openai:hy41-flash` | prebuilt serving image named in the card | n/a | with the card |
| `lmsysorg/sglang:hy4.1-flash` | prebuilt serving image, x86 and Arm | n/a | with the card |

The weights existed on Hugging Face for two days before the announcement: both repositories were created within a minute of each other on 22 December and last modified on 24 December at 08:06 UTC.

One difference between the two collections matters if you plan to compare them. November's family carries four repositories (`Hy4-flash`, `Hy4-flash-base`, `Hy4-flash-FP8`, `Hy4`); December's carries two, the BF16 instruct model and its INT4 build. No base model and no FP8 build for 4.1, which OrcaRouter also notes. Software support is still landing: the card's quickstart installs Transformers from a pull-request ref (`refs/pull/50903/head`), and the config declares `transformers_version: 5.23.0` with `model_type: hy_v4_flash`.

```python
# Read the two repos' own metadata, and the Hy4-flash repo it replaced.
import json, urllib.request

for repo in ("tencent/Hy4.1-flash", "tencent/Hy4.1-flash-INT4", "tencent/Hy4-flash"):
    req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}",
                                 headers={"User-Agent": "curl/8"})
    d = json.load(urllib.request.urlopen(req, timeout=60))
    st = d["safetensors"]
    print(f"{repo:26s} created {d['createdAt'][:10]}  "
          f"{st['total']:>15,d} params  {st['totalFileSize']/1e9:7.2f} GB  "
          f"{d['cardData'].get('license_name')}")
```

```text
tencent/Hy4.1-flash        created 2026-12-22  220,257,630,765 params   440.53 GB  tencent-hy-license
tencent/Hy4.1-flash-INT4   created 2026-12-22   91,736,046,125 params   215.39 GB  tencent-hy-license
tencent/Hy4-flash          created 2026-11-17  220,251,201,958 params   440.52 GB  tencent-hy-license
```

Note the third line's parameter count against the second's. The BF16 model stores 220,257,630,765 elements; the INT4 repository's header counts 91,736,046,125, because packing four 4-bit weights into one int32 counts the int32 once and carries the 8-bit scales separately. Element counts in a packed checkpoint are not parameter counts.

## Weighing 132 shards without downloading them

A safetensors file begins with an 8-byte little-endian integer giving the length of a JSON header, and the header is a map from tensor name to dtype, shape and byte offsets. One `Range: bytes=0-7` request gives the length; a second request for that many bytes after it gives the map. The first shard of the BF16 repo turns out to hold a single tensor, 144 bytes of JSON for a `[165,008,942, 96]` bfloat16 weight, 31.68 GB of data. It is an Engram table, and it explains the rest of the file.

Fetching all 264 headers and summing bytes by component gives the table below. Every row is the sum of `data_offsets` differences, so the column totals must equal the file sizes the API reports: 440,534,097,179 bytes and 215,392,009,901 bytes. They do, to the byte.

```python
# Weigh the two Hy4.1-flash checkpoints, component by component.
# The byte counts below were measured by reading the header of all 132 shards of
# each repo with HTTP range requests (no weight download). Totals here must equal
# the reported file sizes: 440,534,097,179 bytes (BF16) and 215,392,009,901 (INT4).

BF16 = {
    "routed experts (512 x 41 layers)": 297158049792,
    "Engram hash tables (4 layers)": 126721231872,
    "backbone attention (MLA + indexer)": 9988509696,
    "DFly2.1 drafter (5 layers)": 1704230480,
    "shared expert (1 per layer)": 1160773632,
    "vision tower (27 layers + projector)": 933258720,
    "routed-expert bank projections": 773849088,
    "token embedding": 742391808,
    "LM head": 742391808,
    "dense MLP (layer 0 only)": 254810112,
    "Engram projections and norms": 191131424,
    "MoE router and output norms": 129310720,
    "norms and hyper-connections": 33746228,
}
INT4 = {
    "routed experts (512 x 41 layers)": 76611059712,
    "Engram hash tables (4 layers)": 126721231872,
    "backbone attention (MLA + indexer)": 5819880448,
    "DFly2.1 drafter (5 layers)": 1277709840,
    "shared expert (1 per layer)": 1160773632,
    "vision tower (27 layers + projector)": 933258720,
    "routed-expert bank projections": 773849088,
    "token embedding": 742391808,
    "LM head": 742391808,
    "dense MLP (layer 0 only)": 254810112,
    "Engram projections and norms": 191131424,
    "MoE router and output norms": 129310720,
    "norms and hyper-connections": 33746228,
}
GB = 1e9
print(f"{'component':38s} {'BF16 GB':>8s} {'INT4 GB':>8s} {'ratio':>6s}")
for k in BF16:
    b, i = BF16[k], INT4[k]
    print(f"{k:38s} {b/GB:8.2f} {i/GB:8.2f} {i/b:6.3f}")
tb, ti = sum(BF16.values()), sum(INT4.values())
print(f"{'total':38s} {tb/GB:8.2f} {ti/GB:8.2f}")
print(f"Engram tables hold {126721231872/ti:.1%} of the INT4 file")
print(f"two components hold {(297158049792+126721231872)/tb:.1%} of the BF16 file")
print(f"everything else holds {(tb-297158049792-126721231872)/GB:.2f} GB")
```

```text
component                               BF16 GB  INT4 GB  ratio
routed experts (512 x 41 layers)         297.16    76.61  0.258
Engram hash tables (4 layers)            126.72   126.72  1.000
backbone attention (MLA + indexer)         9.99     5.82  0.583
DFly2.1 drafter (5 layers)                 1.70     1.28  0.750
shared expert (1 per layer)                1.16     1.16  1.000
vision tower (27 layers + projector)       0.93     0.93  1.000
routed-expert bank projections             0.77     0.77  1.000
token embedding                            0.74     0.74  1.000
LM head                                    0.74     0.74  1.000
dense MLP (layer 0 only)                   0.25     0.25  1.000
Engram projections and norms               0.19     0.19  1.000
MoE router and output norms                0.13     0.13  1.000
norms and hyper-connections                0.03     0.03  1.000
total                                    440.53   215.39
Engram tables hold 58.8% of the INT4 file
two components hold 96.2% of the BF16 file
everything else holds 16.65 GB
```

Two rows do all the work. Routed experts shrink by a factor of 3.88, from 297.16 GB to 76.61 GB, and hold 67.5% of the BF16 download. The four Engram tables do not shrink at all: 126.72 GB in both files, 58.8% of the INT4 checkpoint. Everything else, including the vision tower, the 5-layer drafter, both embedding matrices, the shared expert, all attention matrices across 42 layers and the hyper-connection parameters, comes to 16.65 GB: 3.8% of the BF16 file and 7.7% of the INT4 one.

## The dictionary in the middle

Engram is the name Tencent gives a set of learned n-gram lookup tables added at four points in the backbone. The card describes them as "learned bigram and trigram representations, retrieved via multi-head hash lookups"; the config carries the dimensions, `engram_max_ngram_size: 3`, `engram_n_head_per_ngram: 8`, `engram_n_embed_per_ngram: 768`, `engram_vocab_size: [10312000, 10312000]`, plus per-layer hash-bucket ranges in `engram_layer_head_vocab_sizes`.

The shapes in the checkpoint multiply out to the card's 63.5 billion:

| Engram layer (tensor index) | Shape | Parameters | Bytes |
|---|---|---|---|
| 1 | `[164,994,380, 96]` | 15.839 B | 31.679 GB |
| 11 | `[164,999,008, 96]` | 15.840 B | 31.680 GB |
| 21 | `[165,004,086, 96]` | 15.840 B | 31.681 GB |
| 31 | `[165,008,942, 96]` | 15.841 B | 31.682 GB |
| total | | 63.361 B | 126.721 GB |

Each table is 2 n-gram orders times 8 heads times roughly 10.3 million rows times 96 dimensions: 165 million rows of 96 numbers. Two details trip up tooling. The config field `engram_layer_ids` reads `[2, 12, 22, 32]` while the tensors are named `model.layers.1`, `11`, `21` and `31`, so that field looks one-based. And the tables are the only tensors large enough to fill a shard on their own, which is why shard 1 of 132 holds one.

The retrieval cost is trivial and the storage cost is not. A token looks up two orders of eight heads of 96 numbers, 1,536 values per layer, so the compute is a handful of gathers from tables that have to be resident. That is the trade: a cheap lookup whose footprint is more than half of a 4-bit checkpoint.

Which is exactly what the INT4 build does. Its `quantization_config` uses `compressed-tensors` in mixed-precision mode, and the targets name three groups:

- `moe_int4` applies 4-bit symmetric integers, group size 128, to `mlp.experts.*` across every layer.
- `linear_fp8` applies 128x128 block FP8 to three attention matrices: `linear_gate`, `o_proj` and `q_b_proj`.
- `draft_fp8_block_dfly`, `dfly_private_lm_head` and `dfly_lc_proj` apply FP8 and 4-bit to parts of the drafter.

The ignore list covers `lm_head`, the vision tower and the visual prefix. The Engram tables appear in neither list, and both configs carry the flag `engram_fp8_embedding: false`, so the quantiser has a switch for 8-bit Engram embeddings and it ships off. Turning it on is arithmetic: 63.361 B parameters at one byte each is 63.36 GB, which would put the INT4 checkpoint near 152 GB. Nobody has published that build; the ones that exist keep the tables at two bytes or one, never less.

## Where the twelve billion active parameters come from

The card claims 220B total and about 12B active per token, split as text 11.3B plus vision 0.43B. That is testable, because "active" means everything except what a single token does not touch: the 496 of 512 routed experts the router skips, the Engram tables beyond the rows it looks up, and the vision tower and drafter on a text-only request.

The routed-expert bank is a LatentMoE over a 1536-dimension latent, which is why its matrices are smaller than the config's `moe_intermediate_size` suggests: `gate_up_proj` is `[512, 3072, 1536]` and `down_proj` is `[512, 1536, 1536]`, with a pair of `routed_expert_*_proj` matrices projecting 3072 to 1536 either side. One expert is three 1536-square matrices, 7.08 million parameters; the bank is 148.579 billion across 41 layers.

```python
# Reconcile the "12B active" claim against the shipped checkpoint.
# Stored elements come from the BF16 safetensors metadata (220,257,630,765).
STORED = 220_257_630_765
ROUTED_BYTES, ENGRAM_BYTES = 297_158_049_792, 126_721_231_872
VISION_BYTES, DFLY_BYTES, LMHEAD_BYTES = 933_258_720, 1_704_230_480, 742_391_808

latent, experts, layers, top_k = 1536, 512, 41, 16
per_expert = 3 * latent * latent                 # gate, up, down in a 1536-dim latent
bank = experts * per_expert * layers
print(f"one expert {per_expert/1e6:.2f} M params; the bank {bank/1e9:.3f} B")
print(f"measured routed-expert bytes / 2 = {ROUTED_BYTES/2/1e9:.3f} B  (matches: {ROUTED_BYTES/2 == bank})")
idle = bank - bank * top_k // experts
engram = ENGRAM_BYTES // 2
active = STORED - idle - engram - VISION_BYTES // 2 - DFLY_BYTES // 2
print(f"idle experts per token        {idle/1e9:8.3f} B")
print(f"Engram tables                 {engram/1e9:8.3f} B")
print(f"text path, head included      {active/1e9:8.3f} B")
print(f"text path, head excluded      {(active - LMHEAD_BYTES//2)/1e9:8.3f} B   (card says 11.3B)")
print(f"stored per active token       {STORED/(active - LMHEAD_BYTES//2):.1f}x")
```

```text
one expert 7.08 M params; the bank 148.579 B
measured routed-expert bytes / 2 = 148.579 B  (matches: True)
idle experts per token         143.936 B
Engram tables                   63.361 B
text path, head included        11.642 B
text path, head excluded        11.271 B   (card says 11.3B)
stored per active token       19.5x
```

The reconciliation closes, and it reproduces the card's own split: of 220.258 billion stored elements, 143.936 billion are experts the router leaves alone, 63.361 billion are the Engram tables, 0.467 billion are the vision tower and 0.852 billion the drafter, leaving 155.5 billion for the backbone. What remains on the text path is 11.642 billion elements with the output head counted and 11.271 billion with the 371-million-parameter head excluded. The card's 11.3B matches the second figure to within 0.3%.

The ratio at the bottom of the script is the one to carry into a capacity plan. Every active parameter sits behind 19.5 stored ones, a good deal on compute, since 4.6 billion of the 11.3 comes from 16 experts out of 512, and a bad deal on memory, since the 19.5 is what you buy.

## What the community quants did in four days

Quantisation was not left to the vendor. On 28 December the Hugging Face search API returned 169 repositories matching "Hy4.1" from 105 accounts, with 1,176,207 downloads and 961 likes between them. Twenty-nine carry "GGUF" in the name, 18 "EXL3", 16 "MLX", 16 "uncensored" and 14 "abliterated". The largest single artifact is Tencent's own toolkit account: `AngelSlim/Hy4.1-flash-GGUF`, created 24 December at 06:17 UTC, had 204,311 downloads at the time of checking, more than the two official repositories combined.

That repository ships four quant levels in two shards each, and their sizes are the clearest evidence for how the tables behave under compression.

```python
# The four community GGUF quants, by shard size in bytes (Hugging Face file list).
A = {"IQ2_CH": (62736392224, 63360616128), "IQ2_AH": (71635656736, 63360616128),
     "Q4_K_M": (104986517536, 63360616128), "Q3_K": (92010389536, 63360616128)}
ENGRAM_PARAMS = 63_360_615_936          # four tables, from the BF16 shard headers
print(f"{'quant':8s} {'shard 1 GB':>11s} {'shard 2 GB':>11s} {'total GB':>9s}")
for q, (s1, s2) in sorted(A.items(), key=lambda kv: sum(kv[1])):
    print(f"{q:8s} {s1/1e9:11.2f} {s2/1e9:11.2f} {(s1+s2)/1e9:9.2f}")
print("second shard identical in all four:", len({v[1] for v in A.values()}) == 1)
print(f"second shard {63360616128:,d} bytes = {ENGRAM_PARAMS:,d} params at "
      f"{63360616128/ENGRAM_PARAMS:.4f} bytes each + 192 bytes of header")
print(f"floor: IQ2_CH at {sum(A['IQ2_CH'])/1e9:.2f} GB")
```

```text
quant     shard 1 GB  shard 2 GB  total GB
IQ2_CH         62.74       63.36    126.10
IQ2_AH         71.64       63.36    135.00
Q3_K           92.01       63.36    155.37
Q4_K_M        104.99       63.36    168.35
second shard identical in all four: True
second shard 63,360,616,128 bytes = 63,360,615,936 params at 1.0000 bytes each + 192 bytes of header
floor: IQ2_CH at 126.10 GB
```

Shard 2 is 63,360,616,128 bytes in all four quants, and that number is 63,360,615,936 parameters at exactly one byte each plus 192 bytes of GGUF header. It is the four Engram tables, moved out of the quantised file and stored at 8 bits. Sampling the files confirms it: 65,536-byte slices at 1 GiB and at 30 GiB into shard 2 hash identically across IQ2_CH, Q3_K and Q4_K_M, while the same slices in shard 1 differ at every quant level. No quant level goes below one byte per parameter for the tables.

So the two paths to a smaller file stop at the same wall from opposite sides. Tencent's INT4 keeps the tables at 16 bits, 126.72 GB. The community GGUFs cut them to 8 bits, 63.36 GB, and leave them there. The floor for a complete, loadable copy of the model is 126.10 GB, the IQ2_CH build: 62.74 GB of aggressively quantised everything-else plus 63.36 GB of tables. Claims that the model runs in 59 GB do not survive contact with the files. Montuori's measured 127 GB of host RAM is the bfloat16 figure for the tables, and the arithmetic confirms it: 126.72 GB at 16 bits, 63.36 GB at 8.

## The context window is a memory line too

A 1,048,576-token context window is a memory commitment, and the config makes it computable. Hy4.1 flash uses Multi-head Latent Attention with a compressed KV latent of `kv_lora_rank: 512` plus `qk_rope_head_dim: 64`, so the cache holds 576 elements per token per layer rather than the 512 times two of a plain key-value pair. The INT4 checkpoint's quantization config leaves `kv_cache_scheme: null`, so the cache stays at 16 bits, and the card's DFly2.1 section states the drafter keeps no separate cache: it shares the target model's KV and the indexer's selection of up to 2,048 positions.

```python
# The context window is a memory line too: MLA keeps a 576-element latent per
# token per layer (kv_lora_rank 512 + rope 64), and the INT4 config leaves
# kv_cache_scheme null, so the cache stays at 16 bits.
KV_LORA, ROPE, LAYERS, WEIGHTS_INT4 = 512, 64, 42, 215_392_009_901
per_layer = (KV_LORA + ROPE) * 2
per_token = per_layer * LAYERS
print(f"KV cache per token: {per_layer} B per layer, {per_token} B over 42 layers "
      f"({per_token/1024:.2f} KiB)")
for ctx in (32_768, 131_072, 1_048_576):
    print(f"  {ctx:>9,d} tokens -> {ctx*per_token/1e9:6.2f} GB")
print(f"1M tokens of KV cache as a share of the INT4 file: "
      f"{1_048_576*per_token/WEIGHTS_INT4:.1%}")
```

```text
KV cache per token: 1152 B per layer, 48384 B over 42 layers (47.25 KiB)
     32,768 tokens ->   1.59 GB
    131,072 tokens ->   6.34 GB
  1,048,576 tokens ->  50.73 GB
1M tokens of KV cache as a share of the INT4 file: 23.6%
```

One full-context request therefore costs 50.73 GB of cache before any weight is loaded, a quarter of the INT4 checkpoint again. A 128k conversation is 6.34 GB; a 32k one is 1.59 GB. The sparse layers limit compute rather than storage: 12 layers of DeepSeek-style sparse attention select up to 2,048 positions through a compressed indexer at a 4x compression ratio, and the other 30 use a 512-token sliding window, interleaved one to three. The cache for all 42 layers is still allocated per token.

This is the arithmetic that turns "eight accelerators" from folklore into a sum. At 80 GB per accelerator, the INT4 weights need three devices before anything else, four to leave 105 GB for cache and activations, and the vendor's own recipe uses eight. The BF16 weights need six by themselves. A 2-bit quant at 126.10 GB fits two devices with 34 GB left. There is no configuration in which this is a laptop download, and the model card does not pretend otherwise.

## What changed from the previous model, measured

Hy4.1 flash is the same architecture as Hy4-flash. Comparing the two config files field by field, every backbone value is identical: 3072 hidden, 42 layers with 1 dense and 41 MoE, 512 routed experts with 16 per token and 1 shared, 1536 expert dimensions, `kv_lora_rank` 512 and `q_lora_rank` 1024, 32 attention heads, 1,048,576 positions, a 120,832-token vocabulary, the Engram dimensions, and the same layer pattern of 30 sliding-window and 12 sparse-attention layers. The tensor index agrees: 1,964 tensors in November, 1,968 now, with the naming differences confined to the drafter.

| Changed between Hy4-flash and Hy4.1-flash | 17 November | 24 December |
|---|---|---|
| Tensors named `model.dfly_layers.hidden_correction.*` | 5 tensors | removed |
| Tensors named `model.dfly_layers.logit_correction.*` | absent | 7 tensors added, incl. `slot_scale` |
| `model.dfly_layers.mtp_fusion.gate1`, `gate2` | absent | added |
| `dfly_block_size` | 6 | 8 |
| `dfly_intermediate_size`, logit-correction rank and slots | absent | 9,216, 128, 7 |
| Stored elements | 220,251,201,958 | 220,257,630,765 |

The drafter's correction head moved from hidden space to logit space and picked up a confidence head, worth 6,428,807 parameters and 0.01 GB. Beyond that the change is training, not architecture: the card describes WorkBuddy, Tencent's execution harness, wired into the reinforcement-learning loop to target slide editing, spreadsheets, documents, single-prompt frontend builds and computer use, and reports 74.9% task success on OSWorld 2.1, up 6.8 points from Hy4 flash.

Treat that score the way the card does. It is Tencent's own run on its own harness. OrcaRouter notes there is no Artificial Analysis row for independent comparison, and Montuori's survey of the first 24 hours of Arena and deployment reports found agent and frontend scores up, build-and-test scores down, and median cost per completed agent task doubled. The safe conclusion is architectural: if you already run the previous model, 4.1 costs 0.01 GB more and keeps the same serving stack, so testing it is cheap. Whether it is better for your workload is not settled by the card.

## The licence, clause by clause

The weights are released under the Tencent Hy License, Version 1.0, which the licence text describes as derived from Apache License 2.0 "with modifications, mainly the additional commercial terms for large Model-as-a-Service businesses in Section 10". The Hugging Face metadata says `license: other` with `license_name: tencent-hy-license`. Section 10 is short enough to summarise exactly.

- 10.1 defines "MaaS" as giving third parties remote access to model inference or fine-tuning, for example via an API, excluding end-user products whose model capability is confined to specific features or workflows and excluding mere relays to an independently operated third-party model service.
- 10.2 requires a separate written licence for a MaaS business if either aggregate worldwide gross revenue exceeds US$50 million in any consecutive 12-month period, or the product or service has more than 100 million monthly active users in any calendar month.
- 10.3 exempts use "solely for internal purposes", provided neither the work, any derivative, nor their outputs are made available to third parties.
- 10.4 gives the licensing contact as hy_partners@tencent.com.

Read against most deployment contexts, the thresholds do not bite. A university lab, a clinic software vendor, an agricultural advisory service or a county government building a tool for its own staff is below both figures, and 10.3 covers the internal case explicitly. Fine-tuning and redistribution carry the Apache-style obligations of the rest of the licence, including attribution notices. The caveat is procurement rather than permission: `license: other` is not OSI-approved and will trigger a manual legal review where licences are screened against an allowlist.

## How to apply this

The numbers above convert into six decisions. Every row is arithmetic on measured bytes with 80 GB accelerators, before KV cache, activations and framework overhead, none of which are small at long context.

| What you intend to do | Weights to hold | Accelerators at 80 GB | What is left over |
|---|---|---|---|
| Serve the vendor recipe | 215.39 GB (INT4) | 8 | the card's own `--tensor-parallel-size 8` |
| Serve INT4 at short context | 215.39 GB | 4 | 105 GB for cache and activations |
| One request at 1M tokens | 215.39 GB + 50.73 GB cache | 4 at the edge, 8 comfortable | 1M-token cache is a quarter of the weights again |
| Fine-tune | 440.53 GB (BF16) | 8 | optimiser states and activations on top |
| Cheapest inference floor | 126.10 GB (IQ2_CH) | 2 | 34 GB, one 32k request plus slack |
| No hardware at all | none | none | the API, at the rate Montuori reports of $0.07 per million input tokens |

The vendor's serving recipe is specific enough to copy. The vLLM command in the model card runs `tencent/Hy4.1-flash-INT4` with `--tensor-parallel-size 8 --enable-expert-parallel`, `--attention-backend FLASHMLA_SPARSE`, a speculative configuration of seven draft tokens with method `dfly`, and the `hy_v4` tool-call and reasoning parsers. The SGLang cookbook uses `--tp 8 --ep-size 2 --speculative-algorithm DFLY --speculative-dfly-block-size 8`, and its image is published multi-arch for x86 and Arm. Eight is not a leftover from an example; it is what the file size requires.

To reproduce the weighing above you need no weights: request `bytes=0-7` from each `model-XXXXX-of-00132.safetensors`, read the integer, request that many bytes after it, parse the JSON. It took 264 requests and 71 seconds for both checkpoints. It is also the honest way to answer "how big is this really" for any release: a 440 GB download to read a shape costs a day and a bill, a header sweep costs a minute.

For most teams in Kenya and across the region the practical conclusion is to use the API or a rented node and treat the open weights as an option rather than a plan. The option matters for reasons other than price: the licence permits the work, the weights are inspectable, the serving stack is public, and a lab outside the usual three published it. That is a better position for a builder in Nairobi than a year of API-only dependence, and it is worth having even if you never download a shard.

## Key takeaways

| Claim | What the evidence says |
|---|---|
| 220B parameters, about 12B active | Total reproduces at 220,257,630,765 elements; text path is 11.271 B with the output head excluded, 11.642 B with it counted |
| The INT4 checkpoint is the 4-bit build | 215.39 GB of file; the routed experts shrink 3.88x to 76.61 GB, but 126.72 GB of the file is Engram tables still at bfloat16 |
| Engram is 63.5B of the parameters | 63,360,615,936 from four tables of 165 million rows by 96 dimensions, 58.8% of the INT4 download and 28.8% of the BF16 one |
| A 4-bit file for a 12-active model should be small | Every route to a smaller file stops at the tables: vendor bfloat16 (126.72 GB), community GGUF 8-bit (63.36 GB), nothing lower |
| The smallest community quant | IQ2_CH at 126.10 GB, of which 63.36 GB is the untouched tables; a 59 GB build does not exist |
| It runs on a 1M-token context | Yes, at 47.25 KiB of KV cache per token, so 50.73 GB for one full-context request on top of the weights |
| What changed from November | Backbone identical field for field; only the 5-layer drafter changed, from a hidden-space to a logit-space correction head, worth 6.4 M parameters |
| The licence | Tencent Hy License v1.0, Apache 2.0 plus a separate written licence above $50M revenue or 100M monthly users for MaaS; internal use exempt |

## References

1. Tencent Hunyuan, "Hy4.1-flash" model card and CLI quickstart (Hugging Face, repositories created 22 December 2026) — [huggingface.co/tencent/Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash)
2. Tencent Hunyuan, "Hy4.1-flash-INT4" model card and config — [huggingface.co/tencent/Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4)
3. Tencent Hy License, Version 1.0, Sections 10.1 to 10.4 — [huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE](https://huggingface.co/tencent/Hy4.1-flash/blob/main/LICENSE)
4. `config.json`, tencent/Hy4.1-flash (MLA ranks, Engram dimensions, layer pattern, expert counts) — [huggingface.co/tencent/Hy4.1-flash/raw/main/config.json](https://huggingface.co/tencent/Hy4.1-flash/raw/main/config.json)
5. `config.json`, tencent/Hy4.1-flash-INT4 (`quantization_config`, `kv_cache_scheme: null`, `engram_fp8_embedding: false`) — [huggingface.co/tencent/Hy4.1-flash-INT4/raw/main/config.json](https://huggingface.co/tencent/Hy4.1-flash-INT4/raw/main/config.json)
6. Hugging Face API model metadata, `createdAt`, `safetensors.total` and `totalFileSize` — [huggingface.co/api/models/tencent/Hy4.1-flash](https://huggingface.co/api/models/tencent/Hy4.1-flash)
7. AngelSlim, "Hy4.1-flash-GGUF" file list with per-shard byte sizes — [huggingface.co/AngelSlim/Hy4.1-flash-GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF)
8. Tencent Hunyuan, "Hy4-flash" model card, November release, used for the config and tensor comparison — [huggingface.co/tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash)
9. Pandaily, "Tencent Hunyuan Releases Open-Weight Hy4.1 Flash With 220B Parameters and 1M Context" (25 December 2026) — [pandaily.com](https://pandaily.com/tencent-hunyuan-hy4-1-flash-open-weight-220b-parameters-1m-context)
10. Michael Montuori, "Tencent Hy4.1 Flash Open Weights: 12B Active Parameters, 127 GB of Host RAM, and Doubled Task Costs" (dev.to, 26 December 2026) — [dev.to](https://dev.to/mmontuori/tencent-hy41-flash-open-weights-12b-active-parameters-127-gb-of-host-ram-and-doubled-task-costs-36oe)
11. OrcaRouter, "Tencent Hy4.1 Flash Opens Weights: 220B, 12B Active" (24 December 2026) — [orcarouter.ai](https://www.orcarouter.ai/blog/tencent-hy4-1-flash-open-weights)
12. vLLM recipe for tencent/Hy4.1-flash and the SGLang cookbook — [recipes.vllm.ai](https://recipes.vllm.ai/tencent/Hy4.1-flash), [docs.sglang.io](https://docs.sglang.io/cookbook/autoregressive/Tencent/Hy4.1-flash)
13. Tencent, "Hy4.1-flash" GitHub repository — [github.com/Tencent-Hunyuan/Hy4.1-flash](https://github.com/Tencent-Hunyuan/Hy4.1-flash)
14. safetensors format specification, 8-byte little-endian header length and JSON tensor table — [huggingface.co/docs/safetensors](https://huggingface.co/docs/safetensors/index)

## Related posts

- [Four Gigabytes of Medicine: MedGemma 2 on a Phone and the African Benchmark Column](/posts/medgemma-2-four-gigabytes-of-medicine/) — the same question asked of a clinical model
- [Wolof in Five Sizes: What Orange's Open-Weight Release Actually Gives You](/posts/wolof-five-sizes-orange-release/) — open weights that appeared before the announcement
- [Four Bits and a Half: Reading GGUF Blocks and Measuring What Rounding Costs](/posts/four-bits-and-a-half/) — the arithmetic behind the 4-bit and 2-bit labels
- [The Bill for Backprop: auditing activation memory and the recompute budget](/posts/activation-memory-recompute-budget/) — the training-side memory budget
- [Who Survives the Squeeze: auditing a fixed KV cache budget](/posts/kv-cache-eviction-policy-audit/) — why the cache here is linear in context length
- [Who Pays for the Draft: A Break-Even Harness for Speculative Decoding](/posts/speculative-decoding-draft-cost/) — the drafter whose correction head changed
