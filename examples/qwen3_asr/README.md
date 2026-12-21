# Qwen3-ASR on the card

Run records named `artifacts/...` below were kept on the development machine; the `artifacts/` folder is not part of this repository.

Speech to text with [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) on the Chestnut dock's RX 9060, with the part before the first token replayed as one captured graph per audio length and up to 32 clips decoded side by side.

A clip goes through three stages, all of them replays of captured graphs, in BF16:

- **The prefill.** A bucket is a capture shape, not padding: an audio length (`--buckets`, 10, 20 and 30 s by default) whose prefill is captured once as one graph (`prefill.py`) of fixed shapes: the audio encoder and projector (`reference_audio.py`), the prompt's embeddings with the audio in place, and the decoder's pass over the prompt (148, 278 and 408 tokens for a clip that fills the bucket). A clip runs in the smallest bucket that holds the processor's features for it, and the replay computes what the unmodified model computes on the clip as it is: the features fill the bucket's first frames, a key mask in the encoder's attention windows hides the audio tokens past the clip's, and one `index_select` puts the decoder's rows in the order text, the clip's audio, text, then the unused audio rows, so the causal mask keeps the clip's prompt from seeing them. The model never sees silence padding. The replay writes the keys and values to the decode engine's staging cache, the clip's true prompt first. A bucket's graph is built once per process, by one run of the forward under capture, by the first clip that needs it (1.32, 1.59 and 1.78 s for the three buckets in `artifacts/v0.2/qwen3-asr-wer-streams16.json`, `per_bucket`). Only one bucket's graph is alive at a time (the 30 s one holds 1.7 GB), so `transcribe.py` takes its files in order of audio length and builds each bucket once, then prints them in the order given.
- **The copy into a stream.** One device copy (`DecodeEngine.place`) puts the prompt's slots from the staging cache into the clip's stream; the slots after it are overwritten by the decode steps before they are read.
- **The decode.** Clips are decoded `--streams` at a time (16 by default, up to 32), in order of audio length: a batch's clips are prefilled and copied one after another, each into its own stream, then decoded together. Every new token, the first one included, is one replay of a captured step that consumes each stream's previous token, so one read of the weights serves every stream. A stream's tokens depend only on its own prompt. The host reads every stream's state 8 steps at a time and stops when every stream has ended or reached the tokens its prompt and `--max-new` allow, then reads the new tokens once; a batch costs its longest stream.

The unmodified `transformers` forward is not on this path: the model supplies its weight tensors, and its processor the prompt and the log-mel features. What replaces it is checked against it by `check_reference.py` (on the CPU in FP32: the audio encoder and projector, the decoder, and the prefill's cache and first new token on noise of 0.5, 4.2 and 10 s in the 10 s bucket and 14.5 s in the 20 s one, against the model on the clip as it is), and the captured prefill against the eager one and CPU by `tests/e2e/hardware/test_qwen3_prefill.py` on the card.

There are two decode engines, and both read the model's own weight tensors:

- **fused** (the default): `engine.DecodeEngine`, for 1 to 32 streams. Seven kernels (`decode_kernels.py`), launched as `embed`; per layer `attn_norm`, `attn_in`, `attend`, `attn_out`, `mlp_norm`, `mlp_in` and `mlp_out`; then `final_norm`, `head` and `finish`. That is 200 launches per step, whatever the number of streams. The three norm launches write each stream's normalised rows as BF16, the operand of the weight kernel after them. The weight kernels are built on the runtime's few-row block (`ROWS_MATMUL_BLOCK_SOURCE`), which multiplies 16 rows of a weight matrix by every stream's row on the matrix instruction. Each stream's token, cache position, output count and done flag live in a device buffer, so the same captured step is replayed for every token, and the argmax is taken on the card. One stream runs the same kernels as 32: that keeps one code path, and costs about 3.5 % per token against the one-row kernels it replaced (16.64 ms of GPU time against 16.08 ms, the decode-step tables below).
- **reference**: `reference.ReferenceDecoder.step`, the same decoder written in plain PyTorch, captured and replayed, one stream only. It is 3,027 launches per token, with every weight multiply on the backend's one-row (GEMV) kernel.

| File | What it is |
| --- | --- |
| `transcribe.py` | Transcribes audio files; its `transcribe_clip` and `transcribe_all` are shared with `benchmarks/qwen3_asr_wer.py` |
| `prefill.py` | The prefill of one bucket's prompt, captured, writing the decode engine's staging cache |
| `reference_audio.py` | The audio encoder and projector in plain PyTorch, capturable, with the key mask for a clip shorter than its bucket |
| `engine.py` | The fused engine for 1 to 32 streams: weights, buffers, the staging cache, the captured step and the decode loop |
| `decode_kernels.py` | The seven HIP kernels and their launch specs |
| `reference.py` | The plain-PyTorch decoder every faster path is checked against |
| `check_reference.py` | Checks `reference.py`, `reference_audio.py` and the prefill against `transformers` on the CPU |

## Run it

The model must be in the local Hugging Face cache. `transformers` and the audio packages are not dependencies of this repository, so supply them for the run:

```bash
HF_HUB_OFFLINE=1 uv run --no-sync --with 'transformers>=5.13' --with accelerate --with librosa \
    python examples/qwen3_asr/transcribe.py clip.wav
```

Each clip prints one line of timing, then its transcript. The line has this form (the values in angle brackets are filled in; the capture part appears only on the clip that built its bucket's graph):

```text
clip.wav: <s> s of audio in the <bucket> s bucket, <n> prompt tokens, <n> new tokens (<status>); prefill <s> s, after capturing the bucket's graph in <s> s; copy to stream <i> <ms> ms; batch <i> (<n> clips), decoded together: <n> steps replayed, <n> past its longest stream, in <s> s; per step: <ms> ms, <n> launches, <n> USB reads, <n> USB writes
    <transcript>
```

The prefill is the processor's features, their upload and the replay, synchronised. The copy is the device copy into the clip's stream. The rest is the clip's batch's decode, shared by the batch's clips: the steps replayed, those after the batch's longest stream ended, the decode time, and per step the time, launches and USB transfers. The status is `ended` (an end token), `max_new` or `slots_full`. A clip longer than the largest bucket prints `not transcribed` instead.

The host reads every stream's state every 8 steps, so up to 7 steps are replayed after a batch's longest stream ends. The device stops a stream at its end token: from then on it writes nothing. Once every stream of the batch has ended, the first kernel of the next step (`embed`) sets a word that tells the weight kernels so, and they return at once without reading a weight: that first step runs `embed`'s work and returns early everywhere else, and the steps after it read no weight and write nothing. A stream that ended is different from one that reached its budget without an end token. A stream's budget is `min(--max-new, slots - cached prompt)`, so in transcription only a stream limited by its cache slots can reach its budget while a longer stream goes on. The device does not stop such a stream: its done flag stays clear, so on every step after its budget it still runs, `finish` still writes its next token to its row of `out` and advances its position and count, and the norm and weight kernels still store its rows. Every such write stays in that stream's own buffers: `out` has `--max-new` entries per stream and `finish` writes none past them, and `attend` writes the cache slot at the stream's position until it passes the last slot or `finish` stops advancing the position at `--max-new` (after which `attend` rewrites that one slot on each later step). In transcription its budget ended exactly at the last cache slot, so `attend` writes no cache slot after it (`attend` writes nothing at a position past the cache). The host keeps only the tokens within the budget, the engine marks the stream overrun (`StreamPhase.OVERRUN`), its clip's line says `slots_full`, and the next batch begins or idles it. Because its done flag is clear, the word that lets the weight kernels skip stays clear: the steps after the batch's longest stream ends, up to the host's next read, each cost a full step. "Per step" is the decode time over every step replayed, those past the end included, and the launches and USB counts are per step replayed too.

`--engine reference` decodes with the PyTorch step instead, one stream: it needs `--streams 1`, and any other count is refused with a message that says so. `--streams` (default 16, 1 to 32) is how many clips are decoded side by side; each stream has its own cache of `--slots`, 114,688 bytes per slot over the 28 layers (16 streams at 512 slots: 0.94 GB). `--slots` (default 512) is the size of the cache; one that cannot hold the largest bucket's full prompt and one new token is refused at load, because the bucket's graph writes that many slots. A clip decodes up to the slots its own prompt leaves (all but its last prompt token are cached, and each step writes one slot) and up to `--max-new` (default 256) new tokens. With the defaults, a 30 s clip (408 prompt tokens) can decode up to 105 new tokens and a 4.2 s clip (73) up to 256, the `--max-new` limit. `--buckets` takes the bucket lengths in seconds, increasing. A clip longer than the largest bucket is reported as not transcribed (`audio_too_long`). A clip that runs out of slots or reaches `--max-new` before an end token says so in its line (`slots_full`, `max_new`).

Three benchmarks:

```bash
# The decode step at full shapes with random weights (no model needed); --streams 1 to 32
# decodes that many streams from one --prompt (the cache position the timed steps start at)
uv run --no-sync python benchmarks/decoder_step.py --engine fused --streams 16 --prompt 200 \
    --steps 32 --output step-16.json
uv run --no-sync python benchmarks/decoder_step.py --engine fused --streams 16 --prompt 200 \
    --steps 32 --trace --output step-16-trace.json

# Word error rate and speed on the cached LibriSpeech dummy set (73 clips, or the first --clips)
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --no-sync --with 'transformers>=5.13' \
    --with accelerate --with 'datasets<4' --with soundfile --with librosa --with jiwer \
    python benchmarks/qwen3_asr_wer.py --streams 16 --output wer.json

# The same clips on the Mac's own GPU: the unmodified model, FP16 on MPS, --batch clips per
# generate call; the dock is never opened
CHESTNUT_AUTOLOAD=0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
    uv run --no-sync --with 'transformers>=5.13' --with accelerate --with 'datasets<4' \
    --with soundfile --with librosa --with jiwer \
    python benchmarks/qwen3_asr_mac.py --batch 16 --output mac.json
```

Both benchmarks load the model and transcribe one warm-up clip (clip 0, alone) before their clock starts; neither counts the model load (`load_seconds` in the records). `qwen3_asr_wer.py` then resets the prefill graph, so the timed clips build each bucket's graph again inside the wall time, as a fresh process pays it once the on-disk kernel cache is warm, and it also reports the wall without the builds (`wall_seconds_without_captures`). `qwen3_asr_mac.py` scores the same way and times from the first batch's processor call to the last batch's text; its warm-up clip ran alone, so its batched runs pay their first batch shapes inside the clock, as the card pays its graph builds. Both compute the word error rate the same way: text is lower-cased, and every run of characters other than `a-z`, `'` and space becomes one space. Then `jiwer.wer` runs over the whole set. The records state this rule in their `normalisation` field.

## Measured

Everything here is one run each, on one RX 9060 in one dock, on one M1 Pro Mac.

**Real audio**: all 73 clips of the cached LibriSpeech dummy set, 481.0 s of audio, from `benchmarks/qwen3_asr_wer.py` on the card and `benchmarks/qwen3_asr_mac.py` on the Mac (`artifacts/v0.2/qwen3-asr-wer-streams{1,16,32}.json`, `artifacts/v0.2/qwen3-asr-mac-batch{1,8,16,32}.json`). Wall time on the card includes building each bucket's graph. Each rate is a total over a total.

| On the card | 1 stream | 16 streams | 32 streams |
| --- | --- | --- | --- |
| Wall for the 73 clips, builds included | 38.2 s, 12.6 times realtime | 15.7 s, 30.6 times realtime | 15.1 s, 31.9 times realtime |
| Without the three graph builds | 33.5 s | 11.0 s | 10.4 s |
| Graph builds, three buckets | 4.64 s | 4.69 s | 4.66 s |
| Prefill per clip, median | 0.096 s | 0.095 s | 0.095 s |
| Decode, all batches | 25.7 s, 73 batches | 3.33 s, 5 batches | 2.71 s, 3 batches |
| ms per token delivered | 16.89 | 2.18 | 1.78 |
| ms per step replayed | 14.56 | 16.64 | 17.85 |
| Steps replayed, past a batch's longest stream | 1,768, 244 | 200, 15 | 152, 7 |
| Launches per step | 200 | 200 | 200 |
| Word error rate | 3.65 % | 3.65 % | 3.65 % |
| Clips not transcribed, cut short | 0, 0 | 0, 0 | 0, 0 |

| On the Mac's GPU (FP16, `generate`) | batch 1 | batch 8 | batch 16 | batch 32 |
| --- | --- | --- | --- | --- |
| Wall for the 73 clips | 55.6 s, 8.6 times realtime | 28.1 s, 17.1 times realtime | 25.8 s, 18.6 times realtime | 26.0 s, 18.5 times realtime |
| Word error rate | 3.65 % | 3.65 % | 3.65 % | 3.65 % |

At 16 streams the card took 15.7 s against 25.8 s for the Mac at its best batch (16), about 1.6 times faster, at the same word error rate. Of the card's 15.7 s, the prefills are 7.5 s (the batches' `prefill_seconds` summed), the graph builds 4.7 s, the decode 3.3 s and the copies 0.1 s. A token costs 2.18 ms over the whole decode at 16 streams, against 16.89 ms at one stream. The time per step replayed here (16.64 ms at 16 streams) mixes full steps over prompts mostly shorter than the decode-step benchmark's 200 tokens with steps past the end that return early, so it is not that benchmark's figure. Before the replayed prefill and the streams, the same 73 clips took 140.4 s on the card, 3.4 times realtime, with the eager `transformers` forward up to the first token (`artifacts/v0.2/qwen3-asr-wer-fused.json`: 1.58 s per clip on average from the processor call to the first token on the host, where the replayed prefill's 0.095 s runs from the processor call to the replay finished). The replayed prefill alone, still decoding one stream on the earlier kernels, took 42.1 s with builds that then ran the forward twice (`artifacts/v0.2/qwen3-asr-wer-prefill.json`). Every fused-engine record here gives a word error rate of 3.65 %.

**The decode step**, at Qwen3-ASR-1.7B's shapes with random weights: a prompt of 200 tokens, then 32 steps (`artifacts/v0.2/decoder-step-streams*.json`). GPU time is from the stream trace (the `-trace` records); wall time from the untraced record, because reading the trace back adds to wall time. Wall time is 5 decodes of 32 steps, each timed whole and divided by 32, reading every stream's state every 8 replays, as transcription runs it.

| Streams | GPU per step | GPU per token | Wall per step (per token) | Launches | USB reads, writes per step | Records |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 16.64 ms | 16.64 ms | not recorded untraced | 200 | traced only | `decoder-step-streams1-trace.json` |
| 16 | 18.82 ms | 1.18 ms | 18.99 ms (1.19 ms) | 200 | 115.8, 3.0 | `decoder-step-streams16{,-trace}.json` |
| 16, prompt of 400 | 20.42 ms | 1.28 ms | not recorded untraced | 200 | traced only | `decoder-step-streams16-prompt400-trace.json` |
| 32 | 21.50 ms | 0.67 ms | not recorded untraced | 200 | traced only | `decoder-step-streams32-trace.json` |

The step's weight multiplies alone, as one captured graph of 197 plain `F.linear` calls of as many rows as the step has streams (`weights_only.rows`), read 3.44 GB in 15.92 ms of GPU time at one row, 216 GB/s on the one-row GEMV kernel; in 16.75 ms at 16 rows, 205 GB/s on the few-row kernel (16.77 ms in the prompt-400 record); and in 17.41 ms at 32 rows, 198 GB/s, also on the few-row kernel (`gpu.weights_only_ms_median` and `gpu.weights_only_gb_per_s` in the `-trace` records). Most USB reads are completion polls made while the GPU works.

**A step replayed after every stream has ended** (`after_end` and `gpu.after_end_*` in the same records): the step's launches are captured again and replayed with every done flag set, each replay timed alone with a synchronize. At 16 streams that is 0.51 ms of GPU time and 1.10 ms wall, against 19.53 ms wall for a normal step timed the same way (0.45 ms and 0.60 ms of GPU time at 1 and 32 streams).

Where the 16-stream step's GPU time goes (`decoder-step-streams16-trace.json`, `gpu.eager_step_by_label`). The same launches run once eagerly, because a replay is one trace record.

| Launch | Launches | GPU ms |
| --- | --- | --- |
| `mlp_in` | 28 | 6.62 |
| `mlp_out` | 28 | 3.55 |
| `head` | 1 | 2.96 |
| `attn_in` | 28 | 2.26 |
| `attend` | 28 | 2.11 |
| `attn_out` | 28 | 1.18 |
| `attn_norm` | 28 | 0.07 |
| `mlp_norm` | 28 | 0.07 |
| `finish` | 1 | 0.02 |
| `embed` | 1 | 0.003 |
| `final_norm` | 1 | 0.002 |

**Before streams**: the one-stream engine this branch replaced, at the same shapes with random weights, 200 filled cache slots and 50 new tokens. These are its own records and its own field names, kept as history. The PyTorch steps' wall time is one replay followed by a synchronize, timed alone; the fused engine's is a whole decode of 50 tokens divided by 50.

| Per token, one stream | GPU (stream trace) | Wall | Launches | USB reads, writes | Records |
| --- | --- | --- | --- | --- | --- |
| PyTorch step replayed, multiplies on WMMA | 46.52 ms | 47.28 ms | 3,027 | 244.5, 3.0 | `artifacts/v0.2/decoder-step-baseline{,-trace}.json` |
| PyTorch step replayed, multiplies on GEMV | 25.41 ms | 26.24 ms | 3,027 | 160.3, 3.0 | `artifacts/v0.2/decoder-step-gemv{,-trace}.json` |
| Fused engine, one-row kernels, 143 launches | 16.08 ms | 16.22 ms | 143 | 97.9, 3.0 | `artifacts/v0.2/decoder-step-fused{,-trace}.json` |

On real audio, before the replayed prefill, the reference step decoded the 73 clips at a word error rate of 3.83 % in 156.8 s (`artifacts/v0.2/qwen3-asr-wer-reference.json`). It and the fused engine gave identical transcripts on 72 of the 73 clips. The other one is the 29.4 s clip (index 4), where they part at the ninth new token ("Up Guards" against "upguards"). I fed the eager `transformers` BF16 forward the prompt and the eight shared tokens, and it puts both candidates at exactly the same logit (32.25). That check is a scratch script, not a record. The fused engine keeps activations in FP32, while the PyTorch step rounds them to BF16 as `transformers` does, so the tie breaks differently.

## Not covered

- 73 short read-speech clips, one run each on one card and one Mac. Other audio and other cards are untested; more than 32 streams is refused (the few-row kernel takes 2 to 32 rows).
- A clip longer than the largest bucket (30 s by default) is refused, not split.
- Every clip pays for its whole bucket's compute: a 3 s clip's replay runs the 10 s shapes, though what it computes for the clip is the 3 s clip's. The clips' prefills run one after another, not batched: at 16 streams they are 7.5 s of the 15.7 s.
- The first clip of each bucket in a process pays the bucket's graph build, about 1.3 to 1.8 s each.
- Greedy decoding only, BF16 only: the fused step refuses FP16 weights. A batch's streams start together and the batch runs until its longest stream ends: a stream that ends early waits for it.
- Steps past a batch's longest stream are still replayed, 15 of 200 at 16 streams (3.0 per batch), until the host's next read. The device skips their work, but each still costs about 0.5 ms of GPU time and its launches, or a full step while an overrun stream is in the batch.
- The fused kernels are written for this decoder's layout: grouped-query attention, per-head q/k RMSNorm, a SiLU MLP and a tied head. `reference.from_qwen3` refuses other Qwen3 variants.
- The engine's own correctness tests use a small configuration (`tests/e2e/hardware/test_qwen3_engine.py`). At full size, the evidence is the benchmarks above and the transcripts: every card run above gives the same word error rate.
