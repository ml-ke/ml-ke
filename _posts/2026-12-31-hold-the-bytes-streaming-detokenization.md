---
title: "Hold the Bytes: streaming detokenization for scripts a tokenizer splits"
date: 2026-12-31 00:00:00 +0300
categories: [LLM, AI Engineering]
tags: [tokenization, streaming, utf-8, byte-level bpe, tiktoken, transformers, vllm]
image:
  path: /assets/img/cover-hold-the-bytes-streaming-detokenization.webp
  alt: "Three byte slips labelled E1, 88 and B0 drop into a holding tray that releases one Ethiopic letter, beside three replacement diamonds printed early by a pipe that does not wait"
---

> **The short version**
> A byte-level tokenizer cuts text into byte strings, and its cuts do not respect character boundaries. In `cl100k_base`, a 25-character Amharic sentence is 65 bytes in 60 tokens, 40 of the 60 token boundaries fall inside a character, and decoding each token on its own prints 60 replacement glyphs for 25 characters. A ten-line incremental decoder prints the sentence exactly. The same split distorts two numbers in a serving stack: a client that counts a token by the text its chunk carries loses 58.3% of the Amharic tokens (44.4% under `o200k_base`), and a streamer that re-decodes its whole buffer on every step decodes 149,789,115 characters to emit 14,981.
{: .prompt-info }

A chat endpoint does something a batch endpoint never does: it turns a partial byte sequence into text before the sequence is complete. If a reply contains the Ethiopic letter ኢ, the encoder splits it into three single-byte tokens. A client that decodes each token as it arrives holds `b'\xe1'` and nothing printable. `bytes.decode("utf-8", errors="replace")` answers the question cheaply, with `\ufffd`, the replacement character. Three tokens, three diamonds, one letter.

The problem lives in the last hop of a serving stack, after the GPU work is done, and it survives an English-only test suite by construction. This post measures it on six scripts and two vocabularies, then follows two quantities it distorts: the token count a stream reports and the work its decoder does. [The tokenizer cost post](/posts/morena-open-african-language-model-tokenizer/) and [the file-size post](/posts/dictionary-half-the-download/) both read a vocabulary from the outside; this one reads the last conversion back to text.

## A token is a byte string, not a character

GPT-2's encoder made the choice the GPT-family vocabularies still use: map all 256 byte values to printable unicode strings with `bytes_to_unicode()`, then run the merges over those strings. The docstring gives the reason. Working on unicode directly needs a large vocabulary to avoid unknown tokens (it estimates about 5K entries at a 10B-token dataset), and the mapping avoids the whitespace and control characters that "the bpe code barfs on". A byte alphabet has 256 entries and no unknown token.

A token is therefore a byte string: several characters, one character, or a prefix of one. The tiktoken README gives the average: "On average, in practice, each token corresponds to about 4 bytes." Averages hide the case that matters. In our Amharic sample the ratio runs the other way, 65 bytes in 60 tokens, because those tokens are single bytes.

UTF-8 decides how many bytes a character needs, and RFC 3629 writes the grammar down. A character is one byte in the ASCII range, two in most of Latin-1 and Arabic, three for Ethiopic, Devanagari and CJK, and four for emoji and the higher planes:

| UTF-8 form | first byte | tail bytes | example |
|---|---|---|---|
| 1 byte | 00–7F | 0 | `a` |
| 2 bytes | C2–DF | 1 | `é` U+00E9, `ا` U+0627 |
| 3 bytes | E0–EF | 2 | `ኢ` U+12A2, `क` U+0915, `你` U+4F60 |
| 4 bytes | F0–F4 | 3 | `🎉` U+1F389 |

The first byte states how many tails follow, and bytes 80–BF are tails that are invalid on their own. One byte at a time is a piece that only means something in a group of two, three or four; the group is the character.

## Measuring the split in two vocabularies

The block below counts, per script, how many tokens the text becomes, how many token boundaries fall inside a character, and how many replacement glyphs a per-token decode prints, for `cl100k_base` and `o200k_base`. Those are the vocabularies the GPT-4 and GPT-4o families map to in tiktoken's model table, and the o-series and GPT-5 map to `o200k_base` too. Run it with `pip install tiktoken`; the encoder files download once.

{% raw %}
```python
import tiktoken

SAMPLES = {
    "amharic": "ሰላም ከኢትዮጵያ። ዛሬ አየሩ ጥሩ ነው።",
    "chinese": "今天天气很好，我们去公园散步。",
    "hindi": "आज मौसम अच्छा है।",
    "arabic": "الطقس جميل اليوم.",
    "swahili": "Habari ya asubuhi! Leo hali ya hewa ni nzuri.",
    "emoji": "Hongera! 🎉🇰🇪",
}

def char_edges(text):
    """Byte offsets where a character ends, including 0 for the start."""
    edges, b = {0}, 0
    for ch in text:
        b += len(ch.encode("utf-8"))
        edges.add(b)
    return edges

def audit(enc, text):
    ids = enc.encode(text)
    pieces = [enc.decode_single_token_bytes(i) for i in ids]
    edges, offset, split = char_edges(text), 0, 0
    for p in pieces:
        offset += len(p)
        if offset not in edges:          # the token ends inside a character
            split += 1
    naive = "".join(p.decode("utf-8", errors="replace") for p in pieces)
    return len(ids), split, naive.count("\ufffd")

cl, o2 = tiktoken.get_encoding("cl100k_base"), tiktoken.get_encoding("o200k_base")
print(f"{'script':8s} {'chars':>5s} {'bytes':>5s} | {'cl100k':>6s} {'split':>5s} {'fffd':>4s} | "
      f"{'o200k':>5s} {'split':>5s} {'fffd':>4s}")
for name, text in SAMPLES.items():
    c = audit(cl, text)
    o = audit(o2, text)
    print(f"{name:8s} {len(text):5d} {len(text.encode()):5d} | {c[0]:6d} {c[1]:5d} {c[2]:4d} | "
          f"{o[0]:5d} {o[1]:5d} {o[2]:4d}")
```
{% endraw %}

```text
script   chars bytes | cl100k split fffd | o200k split fffd
amharic     25    65 |     60    40   60 |    45    20   41
chinese     15    45 |     18     4    8 |    11     0    0
hindi       17    45 |     21     8   16 |     5     0    0
arabic      17    31 |     12     0    0 |     6     0    0
swahili     45    45 |     20     0    0 |    15     0    0
emoji       12    21 |     12     6    9 |     9     3    6
```

`fffd` is the count of U+FFFD characters a per-token decode produces; `split` counts token boundaries that land inside a character. On the Amharic row 40 of the 60 boundaries are mid-character.

Four readings of the table:

- Swahili and Arabic never split in either vocabulary: the tokens cover whole characters (17 Arabic characters in 12 tokens at `cl100k_base`). This is why a Latin-only test suite never sees the bug.
- Chinese and Hindi reach zero splits at `o200k_base`, down from 4 and 8 at `cl100k_base`: the larger merge list covers CJK and Devanagari characters directly.
- Amharic improves and does not clear: 60 tokens and 40 splits at `cl100k_base`, 45 tokens and 20 splits at `o200k_base`. Ethiopic characters are rare enough in the merge data that the encoder falls back to the byte alphabet, and the cuts it makes are still inside characters.
- Emoji split in both: 6 of 12 boundaries at `cl100k_base`, 3 of 9 at `o200k_base`. The Kenyan flag in the sample is two regional-indicator codepoints of 4 bytes each.

The larger vocabulary is a partial fix, not a fix, and the number to check is `bytes` against `tokens`, not a model's parameter count.

## What errors="replace" does with half a character

Python's error handlers are documented: `strict` raises, `ignore` drops, `replace` inserts a marker, which for UTF-8 is U+FFFD. The part that matters here is that `replace` is the default in the place most clients decode. tiktoken's `Encoding.decode` has the signature `decode(tokens, errors="replace")` and a docstring warning: "the default behaviour of this function is lossy, since decoded bytes are not guaranteed to be valid UTF-8. You can control this behaviour using the `errors` parameter, for instance, setting `errors=strict`."

Decode `b'\xe1'` alone and the codec cannot know whether a tail is coming, so it reports one invalid sequence; `b'\x88'` alone gets the same answer. The three single-byte tokens of ኢ therefore print three U+FFFD in a naive client, and the sample's 20 Ethiopic characters (18 letters, two full stops of 3 bytes each) print 60 diamonds, the same count as the tokens.

The same fault appears on a non-streaming path: when generation stops mid-character, which `max_tokens` does routinely, a decoder called once on the whole id list has no later bytes to wait for. vLLM issue #59089 (28 September 2026) records the parity break. The ordinary route returned an answer that ends on a rainbow emoji; the non-streaming derender returned the same string with `\ufffd` appended. Their repro swept `max_tokens` 1 to 24 and compared only rows where both routes emitted the same ids: 6 differing rows of 70 for chat and 8 of 69 for completions, the same on 0.27.1 and 0.29.0, and "every differing row adds exactly one U+FFFD that the ordinary answer does not contain". At `max_tokens=1` the ordinary route returned the empty string and the derender returned `' \ufffd'`. The fix pull request ([#59138](https://github.com/vllm-project/vllm/pull/59138)) gives the diagnosis: "HuggingFace's decoder has no context for buffering and automatically converts unresolved trailing bytes into \ufffd (errors=\"replace\")". The ordinary route had used vLLM's `detokenize_incrementally`, which holds the bytes.

A decoder rule can produce the same class of fault with no missing buffer. vLLM issue #67755 (15 November 2026) has a Tekken Mistral tokenizer returning `'Hi 🤖 数学 ok'` as `'Hi ��� ��学 ok'` when special tokens are kept, and `'URGENCY🌶️'` as `'URGENCY'`, with the character at the end of the output dropped. With `skip_special_tokens=True` the same ids decoded correctly.

The serving code writes the fix down. vLLM's `detokenize_incrementally` keeps two offsets per request so it can re-decode a small window with the context a cleanup rule needs, then checks the result: if the new text is no longer than the prefix text, or it ends with `\ufffd`, return an empty string and keep the offsets. The comment gives the reason: "utf-8 char at the end means it's a potential unfinished byte sequence from byte fallback tokenization." HuggingFace's `TextStreamer` takes the other route, decoding the whole cache and printing only the suffix, and a comment on main states the wait rule for symbol characters: "Symbols wait for the next space: they may start some formatting (`\n`, `<br>`) or be an incomplete character (`\ufffd`)."

## The decoder that waits

The runnable version of the hold is shorter than the explanation. `codecs.getincrementaldecoder("utf-8")` returns a decoder object that keeps the incomplete tail between calls: feed each token's bytes with `final=False`, and call it once more with `final=True` when the stream ends. The class below wraps that, counts the empty steps, and tracks how many bytes it is holding.

{% raw %}
```python
import codecs, tiktoken

class HoldBack:
    """Byte-level BPE detokenizer that never emits half a character."""
    def __init__(self):
        self._dec = codecs.getincrementaldecoder("utf-8")("replace")
        self.held = 0
        self.peak_held = 0
        self.empty_steps = 0
        self.run = 0
        self.longest_hold = 0

    def feed(self, token_bytes):
        text = self._dec.decode(token_bytes, final=False)
        self.held += len(token_bytes) - len(text.encode("utf-8"))
        self.peak_held = max(self.peak_held, self.held)
        if text:
            self.run = 0
        else:
            self.empty_steps += 1
            self.run += 1
            self.longest_hold = max(self.longest_hold, self.run)
        return text

    def flush(self):
        rest = self._dec.decode(b"", final=True)   # releases, or replaces, the tail at end of stream
        self.held = 0
        return rest

enc = tiktoken.get_encoding("cl100k_base")

# One word: three characters, nine bytes
word = "ሰላም"
h = HoldBack()
for tid in enc.encode(word):
    b = enc.decode_single_token_bytes(tid)
    print(f"id {tid:6d}  bytes {b!r:12s} -> {h.feed(b)!r}")
print("flush ->", repr(h.flush()))

SAMPLES = {
    "amharic": "ሰላም ከኢትዮጵያ። ዛሬ አየሩ ጥሩ ነው።",
    "chinese": "今天天气很好，我们去公园散步。",
    "hindi": "आज मौसम अच्छा है।",
    "arabic": "الطقس جميل اليوم.",
    "swahili": "Habari ya asubuhi! Leo hali ya hewa ni nzuri.",
    "emoji": "Hongera! 🎉🇰🇪",
}
print()
for name, text in SAMPLES.items():
    h = HoldBack()
    ids = enc.encode(text)
    out = [h.feed(enc.decode_single_token_bytes(i)) for i in ids] + [h.flush()]
    print(f"{name:8s} tokens={len(ids):3d} empty_delta={h.empty_steps:3d} longest_hold={h.longest_hold} "
          f"peak_held_bytes={h.peak_held} exact={''.join(out) == text}")
```
{% endraw %}

```text
id    157  bytes b'\xe1'      -> ''
id    230  bytes b'\x88'      -> ''
id    108  bytes b'\xb0'      -> 'ሰ'
id    157  bytes b'\xe1'      -> ''
id    230  bytes b'\x88'      -> ''
id    233  bytes b'\x8b'      -> 'ላ'
id    157  bytes b'\xe1'      -> ''
id    230  bytes b'\x88'      -> ''
id    251  bytes b'\x9d'      -> 'ም'
flush -> ''

amharic  tokens= 60 empty_delta= 35 longest_hold=2 peak_held_bytes=2 exact=True
chinese  tokens= 18 empty_delta=  4 longest_hold=1 peak_held_bytes=2 exact=True
hindi    tokens= 21 empty_delta=  6 longest_hold=1 peak_held_bytes=2 exact=True
arabic   tokens= 12 empty_delta=  0 longest_hold=0 peak_held_bytes=0 exact=True
swahili  tokens= 20 empty_delta=  0 longest_hold=0 peak_held_bytes=0 exact=True
emoji    tokens= 12 empty_delta=  5 longest_hold=2 peak_held_bytes=3 exact=True
```

The trace argues for keeping bytes rather than token ids. Tokens 157 and 230, `b'\xe1'` and `b'\x88'`, start three different characters in a row: ሰ, ላ and ም. The third byte decides which. No rule that looks at ids alone can tell a first byte from a middle byte, so the decoder holds the bytes until the group closes.

The summary lines give the accounting a client needs. On the Amharic sample 35 of 60 tokens emit nothing on the step that delivers them, the longest wait is 2 tokens, and the most the decoder holds is 2 bytes. The emoji sample holds 3, the largest of the six, because a 4-byte character needs three tokens before it completes. `exact=True` is the invariant worth asserting: the joined stream equals the original text for every script.

`flush()` is the one place a genuinely truncated character should become U+FFFD: the stream ended mid-character, no later byte can complete it, and a replacement glyph is the honest report. What must not happen is a U+FFFD at token 3 of a 4,000-token stream, and the decoder above does not print one.

Two limits. This version needs the token bytes; tiktoken exposes them with `decode_single_token_bytes`, while the detokenizers in vLLM and HuggingFace work from token strings, because `convert_tokens_to_string` is what the tokenizer API offers. And a byte decoder suits byte-level BPE, not SentencePiece: the text at [#49675](https://github.com/huggingface/transformers/issues/49675) notes that an alternative which "decodes tokens one by one" "breaks SentencePiece spaces and multi-byte characters". Decoding a window and emitting the suffix handles both families, at the cost of the re-decoding work the next two sections measure.

## The token count the text does not carry

Streaming a token with an empty delta creates a counting problem, because downstream code counts what it sees. vLLM issue #75020 (16 December 2026, open) reports the result for `reasoning_tokens`: with a reasoning parser on the Python frontend, a streamed completion returns fewer reasoning tokens than a non-streaming call on the same ids, "when the reasoning contains a character split across tokens (emoji, rare CJK, Korean, Hindi, ...). The streamed text is correct. Only the count is low."

Their table, non-streamed over streamed:

| reasoning text | qwen3 parser | glm47 parser |
|---|---|---|
| English | 8 / 8 | 8 / 8 |
| two emoji | 11 / 9 | 11 / 9 |
| rare CJK | 12 / 10 | 12 / 10 |
| Korean | 16 / 15 | 20 / 17 |
| Hindi | 31 / 24 | 33 / 24 |

The repro is small enough to copy: six tokens inside `<think>`, including a melting-face emoji (U+1FAE0) the tokenizer splits into three, count as 6 delivered in one chunk and 4 delivered one token per chunk. "A token that ends inside a multi-byte UTF-8 character is streamed with an empty `delta_text`, and its text arrives with a later token", and the scanner "returns nothing for an empty delta with no special-token ids, so that token is never counted". The fix keeps a deferred count and adds it to the text that follows. Scope: the Python frontend, including multimodal models and the render server; the Rust frontend assigns those tokens to the following text and "looks unaffected".

The block below applies that rule to the six samples: count a token when its chunk carries text, and not when the chunk is empty.

{% raw %}
```python
import codecs, tiktoken

SAMPLES = {
    "amharic": "ሰላም ከኢትዮጵያ። ዛሬ አየሩ ጥሩ ነው።",
    "chinese": "今天天气很好，我们去公园散步。",
    "hindi": "आज मौसम अच्छा है।",
    "arabic": "الطقس جميل اليوم.",
    "swahili": "Habari ya asubuhi! Leo hali ya hewa ni nzuri.",
    "emoji": "Hongera! 🎉🇰🇪",
}

def counted_by_text(enc, text):
    """A stream client that counts a token only when its chunk carries text."""
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    ids = enc.encode(text)
    counted = sum(1 for i in ids
                  if dec.decode(enc.decode_single_token_bytes(i), final=False))
    return len(ids), counted

for encname in ("cl100k_base", "o200k_base"):
    enc = tiktoken.get_encoding(encname)
    print(encname)
    print(f"  {'script':8s} {'tokens':>6s} {'counted':>7s} {'lost':>5s} {'lost %':>7s}")
    for name, text in SAMPLES.items():
        n, c = counted_by_text(enc, text)
        print(f"  {name:8s} {n:6d} {c:7d} {n - c:5d} {(n - c) / n * 100:6.1f}%")
```
{% endraw %}

```text
cl100k_base
  script   tokens counted  lost  lost %
  amharic      60      25    35   58.3%
  chinese      18      14     4   22.2%
  hindi        21      15     6   28.6%
  arabic       12      12     0    0.0%
  swahili      20      20     0    0.0%
  emoji        12       7     5   41.7%
o200k_base
  script   tokens counted  lost  lost %
  amharic      45      25    20   44.4%
  chinese      11      11     0    0.0%
  hindi         5       5     0    0.0%
  arabic        6       6     0    0.0%
  swahili      15      15     0    0.0%
  emoji         9       7     2   22.2%
```

Under that rule the Amharic sample loses 35 of 60 tokens, 58.3%, and `o200k_base` still loses 20 of 45, 44.4%. Emoji lose 41.7% and 22.2%. Chinese and Hindi lose nothing under `o200k_base` and 22.2% and 28.6% under `cl100k_base`. This block simulates the accounting rule on tiktoken vocabularies; it is not vLLM's scanner and the texts are not their reasoning traces, so the right comparison is the direction and the rough size. Their Hindi row, 31 to 24, is a 22.6% loss.

The rule that survives is to count token ids. Where an API reports usage separately, read that number instead of counting text chunks, since the same service already computed it in the non-streaming path. A test that compares streamed and non-streamed counts on one prompt containing an emoji would have caught this on the day it was written.

## What the whole-buffer decoder costs

The third quantity is the work of the decoder itself. HuggingFace's `TextStreamer.put` appends the new token to `self.token_cache` and calls `self.tokenizer.decode(self.token_cache, **self.decode_kwargs)` on every step. The cache resets at a newline, keeping the last token as context, so a long single-line answer (JSON, a tool call, code, CJK) is re-decoded from the start on every token. Issue [#49675](https://github.com/huggingface/transformers/issues/49675) (16 October 2026) names the cost: quadratic on long lines. "With the Qwen2.5 tokenizer a 20k-token line spends about 20 s in decode, more than generation itself on a small model. `TextIteratorStreamer` and `AsyncTextIteratorStreamer` inherit it."

The pull request that followed, [#49676](https://github.com/huggingface/transformers/pull/49676), keeps the decoded text before a window of the last 32 to 64 tokens and decodes only the window, moving it forward when the new window decodes to the end of the current text. If the window contains a replacement character, it falls back to the whole cache. The PR reports no differences across 19,200 random streams and six tokenizer families, with these decode times (median of 7 runs):

| tokenizer | text | tokens | main | bounded window |
|---|---|---:|---:|---:|
| Qwen2.5 | prose | 1,000 | 52.6 ms | 7.1 ms |
| Qwen2.5 | prose | 20,000 | 20.5 s | 141 ms |
| Qwen2.5 | CJK | 8,000 | 3.58 s | 59 ms |
| Llama-3.2 | JSON | 8,000 | 3.22 s | 60 ms |
| Llama-2 | prose | 8,000 | 8.64 s | 122 ms |
| Qwen2.5 | emoji | 4,000 | 796 ms | 190 ms |

The PR was closed on 10 December 2026 with the comment "Closing as not planned". On main on 30 December `put` still decodes the whole cache. The file last changed on 20 November ([#51036](https://github.com/huggingface/transformers/pull/51036)), and before that on 19 November ([#36708](https://github.com/huggingface/transformers/pull/36708), "Fix long lagging when streaming text without spaces and NJK chars"), so the quadratic path is the shipped one.

The block below builds a long single-line stream from the six samples and counts the characters the decoder is asked to produce when it re-decodes the whole buffer after each token.

{% raw %}
```python
import tiktoken

MIX = ("ሰላም ከኢትዮጵያ። ዛሬ አየሩ ጥሩ ነው። 今天天气很好。 आज मौसम अच्छा है। "
       "Habari ya asubuhi! Hongera! 🎉🇰🇪 ")

enc = tiktoken.get_encoding("cl100k_base")
ids = enc.encode(MIX) * 400

for n in (4_000, 20_000):
    buf, whole = b"", 0
    for i in ids[:n]:
        buf += enc.decode_single_token_bytes(i)              # grow the buffer
        whole += len(buf.decode("utf-8", errors="replace"))  # what TextStreamer.put does each step
    final = len(buf.decode("utf-8", errors="replace"))
    print(f"tokens={n:6d} final_chars={final:6d} whole_buffer_chars={whole:11,d} "
          f"ratio={whole / final:6.0f}x")
```
{% endraw %}

```text
tokens=  4000 final_chars=  2983 whole_buffer_chars=  5,957,703 ratio=  1997x
tokens= 20000 final_chars= 14981 whole_buffer_chars=149,789,115 ratio=  9999x
```

The ratio settles near half the token count, because step k decodes k tokens' worth of text: the sum of the prefix lengths grows with the square of the token count while the final text grows in proportion to it. The character counts are arithmetic, not seconds: the UTF-8 codec, cleanup rules and Python's call overhead do not cost the same per character, and the measured seconds are the ones quoted above. What the arithmetic shows is the shape: the work per stream grows with the square of its length, and for a long single-line answer that decides whether the decoder keeps up with generation.

## The stop string is the third thing you hold

Stop sequences add a second buffer with a different rule. To avoid streaming a stop marker before it matches, a server has to hold the last `max(len(stop)) - 1` characters, which for `</think>` is seven characters. vLLM PR [#64062](https://github.com/vllm-project/vllm/pull/64062) (27 October 2026, open) describes both the hold and a misalignment: "the detokenizer holds back the last `max(len(stop)) - 1` chars, but not the tokens they decode from." With stop strings set, the stream sends token ids ahead of their text, and parsers that match markers by token id mis-split. Their table: with Qwen3 and the `hermes` parser, `{"cmd": "echo hi"}` streams as `{"cmd": "echo hi"}}`; with GLM-4.7 the arguments come back empty; with `deepseek_r1` the reasoning is cut at `…saf` and the content begins with `/think>`. The fix holds text at token boundaries and sends each output's tokens with exactly the text they cover. The cost in their microbenchmarks is "about +10(DELTA, the online serving path)~20%(CUMULATIVE, offline AsyncLLM path) of performance regression for stop only case".

The hold rule itself is short enough to write out. The block below streams four deltas through a stop string of eight characters; the second delta cuts the marker in half.

{% raw %}
```python
def safe_prefix(text, stops):
    """Split text into (safe to emit, must hold) given the stop strings still in play."""
    keep = 0
    for s in stops:
        for k in range(min(len(s) - 1, len(text)), 0, -1):
            if text.endswith(s[:k]):
                keep = max(keep, k)
                break
    return text[:len(text) - keep], text[len(text) - keep:]

stops = ["</think>"]
pending, fired = "", False
chunks = ["The answer is 4", "2.</th", "ink> ignore the rest", " of this line."]

print(f"{'delta':22s} {'emitted':20s} held after step")
for chunk in chunks:
    pending += chunk
    if not fired:
        for s in stops:
            if s in pending:
                pending = pending[:pending.index(s)]   # keep what came before the marker
                fired = True
    out, pending = safe_prefix(pending, [] if fired else stops)
    print(f"{chunk!r:22s} {out!r:20s} {pending!r}")
```
{% endraw %}

```text
delta                  emitted              held after step
'The answer is 4'      'The answer is 4'    ''
'2.</th'               '2.'                 '</th'
'ink> ignore the rest' ''                   ''
' of this line.'       ' of this line.'     ''
```

A client that searched each delta for the marker would miss this stop, because the marker arrives as `</th` then `ink>`. The hold makes the second delta emit `2.` and keep the four characters `</th`; the third delta completes the marker, nothing is emitted, and the stop fires. The last row shows the simplification: real servers stop generating after a match, while this loop disarms the stop list and lets the rest through, the behaviour an `include_stop_str_in_output=False` stream shows for text after an earlier stop.

Two holds, one on characters and one on stop prefixes, meet in the same serving code, and keeping text and token ids aligned across both is what #64062 is about. Issue #75020 connects them in one sentence: "Stop strings add a separate misalignment (text held back, token ids not), which #64062 fixes."

## A checklist for the last hop

- **Assert the invariant per script.** Feed the token bytes one at a time and assert the joined stream equals the decode of the full sequence with no U+FFFD; the block above prints `exact=True`.
- **Put a non-Latin script in the suite.** Amharic, Hindi, Chinese or an emoji is enough; a Latin-only suite passes by construction.
- **Count tokens from ids, or from the server's usage object.** Never from delta text; the empty delta that a held character produces is a real token.
- **Decide the end-of-stream rule once.** A U+FFFD at a `max_tokens` cut reports a character that was lost. In the middle of a stream it reports a decoder that did not wait.
- **Budget the stop hold.** `max(len(stop)) - 1` characters, and the tokens for them have to be held with them.
- **Bound the re-decode.** The byte decoder (a few bytes held per step) or a bounded window with a U+FFFD fallback; size it in characters decoded, not only wall clock.
- **Check who holds the bytes.** An API that sends only strings per chunk has already chosen `errors="replace"` for you. Prefer streams that carry token ids, or servers that hold the partial character back.

## Key takeaways

| What the stream did | Measured | What to do instead |
|---|---|---|
| Amharic sentence, `cl100k_base` | 25 characters, 65 bytes, 60 tokens; 40 boundaries inside a character; 60 replacement glyphs from a per-token decode | Hold the bytes: 35 empty deltas, exact text |
| A bigger vocabulary as the fix | `o200k_base` cuts Amharic tokens to 45 and splits to 20; Chinese, Hindi and Arabic reach 0 splits | Check the script you serve; the vocabulary covers what its merge list reached |
| Counting tokens by the text each chunk carries | 58.3% of Amharic tokens lost at `cl100k_base`, 44.4% at `o200k_base`; vLLM #75020 reports Hindi 31 to 24 | Count token ids or read `usage`; compare streamed and non-streamed counts in a test |
| Re-decoding the whole buffer per token | 20,000 tokens decode 149,789,115 characters for 14,981 of text, 9,999x; the issue measures 20.5 s against 141 ms for a bounded window | Incremental decoder, or a bounded window with a U+FFFD fallback |
| Stop strings across chunk boundaries | Marker split as `</th` + `ink>`; held tail is `max(len(stop)) - 1` characters | Hold the tail, and align token ids with the text they cover |

## References

1. tiktoken, `Encoding.decode` signature and lossy-default warning — [github.com/openai/tiktoken/blob/main/tiktoken/core.py](https://github.com/openai/tiktoken/blob/main/tiktoken/core.py)
2. tiktoken README, byte pair encoding and "about 4 bytes" per token — [github.com/openai/tiktoken](https://github.com/openai/tiktoken)
3. tiktoken model-to-encoding table (`gpt-4-` to `cl100k_base`, `gpt-4o-` and `gpt-5` to `o200k_base`) — [github.com/openai/tiktoken/blob/main/tiktoken/model.py](https://github.com/openai/tiktoken/blob/main/tiktoken/model.py)
4. OpenAI GPT-2 `encoder.py`, `bytes_to_unicode()` and its docstring — [github.com/openai/gpt-2/blob/master/src/encoder.py](https://github.com/openai/gpt-2/blob/master/src/encoder.py)
5. RFC 3629, UTF-8, section 4 restates the UTF-8 ABNF — [rfc-editor.org/rfc/rfc3629.txt](https://www.rfc-editor.org/rfc/rfc3629.txt)
6. Python standard library, `codecs.getincrementaldecoder` and the `final` argument — [docs.python.org/3/library/codecs.html](https://docs.python.org/3/library/codecs.html#codecs.getincrementaldecoder)
7. Hugging Face transformers, issue #49675, "TextStreamer re-decodes the whole line on every token (quadratic on long lines)" (16 October 2026) — [github.com/huggingface/transformers/issues/49675](https://github.com/huggingface/transformers/issues/49675)
8. Hugging Face transformers, pull request #49676, bounded-window fix measured on 19,200 streams, closed 10 December 2026 — [github.com/huggingface/transformers/pull/49676](https://github.com/huggingface/transformers/pull/49676)
9. Hugging Face transformers, `src/transformers/generation/streamers.py` on main (read 30 December 2026) — [github.com/huggingface/transformers/blob/main/src/transformers/generation/streamers.py](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/streamers.py)
10. vLLM, issue #59089, non-streaming derender appends U+FFFD (28 September 2026) — [github.com/vllm-project/vllm/issues/59089](https://github.com/vllm-project/vllm/issues/59089)
11. vLLM, pull request #59138, parity fix and the `errors="replace"` diagnosis — [github.com/vllm-project/vllm/pull/59138](https://github.com/vllm-project/vllm/pull/59138)
12. vLLM, issue #67755, Tekken Mistral tokenizers garble multi-byte characters when special tokens are kept (15 November 2026) — [github.com/vllm-project/vllm/issues/67755](https://github.com/vllm-project/vllm/issues/67755)
13. vLLM, issue #75020, streamed `reasoning_tokens` undercounts when a character is split across tokens (16 December 2026) — [github.com/vllm-project/vllm/issues/75020](https://github.com/vllm-project/vllm/issues/75020)
14. vLLM, pull request #64062, align streamed token ids with stop-buffered text (27 October 2026) — [github.com/vllm-project/vllm/pull/64062](https://github.com/vllm-project/vllm/pull/64062)
15. vLLM, `vllm/tokenizers/detokenizer_utils.py`, `detokenize_incrementally` and its trailing-U+FFFD check — [github.com/vllm-project/vllm/blob/main/vllm/tokenizers/detokenizer_utils.py](https://github.com/vllm-project/vllm/blob/main/vllm/tokenizers/detokenizer_utils.py)
16. transformers, pull request #36708, "Fix long lagging when streaming text without spaces and NJK chars" (19 November 2026) — [github.com/huggingface/transformers/pull/36708](https://github.com/huggingface/transformers/pull/36708)

## Related posts

- [The Tokenizer Was the Point: Measuring MORENA, an Open 1.5B Model for 12 African Languages](/posts/morena-open-african-language-model-tokenizer/) — what a vocabulary costs per byte
- [The Dictionary Is Half the Download: weighing Tencent's Hy4.1 Flash open weights](/posts/dictionary-half-the-download/) — the tokenizer's share of a checkpoint
- [Thirteen Languages and a Call Queue: Reading Botlhale's Vela 4.0 Launch](/posts/thirteen-languages-call-queue-vela-launch/) — a product streaming text in languages that split
- [Four Bits and a Half: Reading GGUF Blocks and Measuring What Rounding Costs](/posts/four-bits-and-a-half/) — the other place a file's label disagrees with its bytes
