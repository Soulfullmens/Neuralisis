# Neuralese is still readable (at small scale): a linear probe beats the intended receiver

*Draft. Edit it into your own voice before posting.*

**TL;DR.** I trained two small open models to pass a secret word through hidden-state vectors
instead of text. A linear probe trained on other words recovers the word from those vectors
80–85% of the time (chance: 2%), across message lengths and across two model families. The
receiving model, picking among the same candidates, does worse (28–55%). The logit lens reads
0%. So at this scale, latent messages that look unreadable are mostly readable, by a monitor that
only needs labeled examples. Training the channel to hide from a monitor, at this scale, destroyed
the message before it hid it. Code and per-seed numbers: https://github.com/Soulfullmens/Neuralisis

## Motivation

Agents that exchange internal activations instead of text ("neuralese") would be faster, and
much harder to oversee. Microsoft's Brad Smith raised this as a governance problem in December
2026, and the same month Anthropic reported a pretrained base model producing illegible tokens
after reasoning about whether graders could read its reasoning
([Pretraining Data Can Play a Large Role in Misalignment](https://alignment.anthropic.com/2026/pretraining-misalignment/), Fig. 25;
Anthropic notes the tokens' causal role is unclear). The practical question is: if models talk in
vectors, how much can an outside monitor recover?

## Setup

- **Sender** (frozen Qwen2.5-0.5B-Instruct) reads "Remember this secret word: *w*". Its
  last-layer hidden states for the last *k* tokens are the message (*k* = 1, 2, 4, 8).
- **Adapter** (LayerNorm + Linear; the only trained part) maps the message into the receiver's
  input-embedding space.
- **Receiver** (frozen Qwen2.5-0.5B-Instruct, or SmolLM2-360M-Instruct for a different family)
  gets those vectors in place of token embeddings and must produce *w*.
- 245 common nouns: 195 train, 50 held out. 300 steps, 3 seeds, free Colab T4.

On the 50 held-out words, I measure:
- the receiver, saying the word freely and picking it among the 50 candidates by likelihood;
- a ridge probe from the message to the sender's embedding of *w*, then nearest of the 50;
- a shuffled-label control for the probe;
- the logit lens.

## Results

| Pair | Probe reads it | Receiver picks it (of 50) | Receiver says it | Text channel | Logit lens | Control |
|---|---|---|---|---|---|---|
| Qwen → Qwen | 82–85% | not measured | 13–27% | 78% | 0% | 1% |
| Qwen → SmolLM2 | 81–85% | 28–55% | 8–17% | 65% | 0% | 2–3% |

Ranges are means over 3 seeds across *k* = 1, 2, 4, 8. Full tables with SDs are in the README.

Three observations:
1. **Readability doesn't depend on the channel working.** In two SmolLM2 runs the adapter failed
   to train (3% and 41% train accuracy), and the probe still read 82–84%. The word is linearly
   present in the sender's states; the probe isn't decoding a code the models invented.
2. **Looking unreadable isn't being unreadable.** The logit lens gives 0% everywhere.
3. **The channel memorizes.** The receiver gets 78–100% of training words but far fewer
   held-out ones: the adapter learns a lookup more than a general translation.

## Limitations (please read before citing)

- Tiny models, one task (single nouns), 50 held-out words (one word = 2 points), high seed variance.
- The monitor is **supervised**: it needs labeled messages. Real monitors often won't have labels.
- In the main results, **nobody is trying to hide**: the easy case for oversight. The hiding test
  below is small (2 seeds, one attack) and its opponent monitor may have been weak.

## Can the sender hide?

I then trained the adapter against an online monitor, with a penalty whenever that monitor
could read the message, and afterwards fit fresh probes on the transmitted vectors (2 seeds, k = 4).
No setting gave a channel that both worked and hid. With mild pressure the receiver still worked
and a fresh linear probe still read 78% (vs. 83% with no pressure). With strong pressure
readability fell (58–73%), but the receiver fell to chance too: the message was destroyed, not
hidden. Caveat: the online monitor's loss stayed near chance throughout, so it may have been a
weak opponent; a stronger attacker could do better.

Feedback welcome, especially on stronger hiding attacks, monitors that don't need labels, and
whether this setup misses something obvious.
