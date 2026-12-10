# Neuralisis

**Can we still read what AI models say to each other when they stop using words?**

Neuralisis is a small, reproducible lab for *neuralese*: models passing hidden-state vectors to
each other instead of text. One model sends a secret word as raw activations, a second model
has to recover it, and an outside monitor tries to read the same message.

![Held-out word accuracy vs. message length](results/qwen-qwen_t4.svg)

## Key result (two model pairs, 3 seeds each)

- **A simple linear monitor reads the hidden message on 80–85% of words it never trained on**,
  at every message length tested (k = 1, 2, 4, 8 vectors), both within one model family
  (Qwen → Qwen) and across two (Qwen → SmolLM2). Chance is 2%. A shuffled-label control stays
  at 1–3%, so this is not a leak in the evaluation.
- **The logit lens reads 0%.** Projected onto the vocabulary, the same vectors look like noise.
  Looking unreadable to naive inspection is not the same as being unreadable.
- **The receiving model does worse than the monitor, even on equal terms.** Saying the word
  freely, it gets 8–27% of held-out words (78–100% on training words: the channel mostly
  memorizes). Picking among the same 50 words the monitor picks from, SmolLM2 gets 28–55%,
  still below the monitor's 81–85%.

At this scale, neuralese is easier for an outside monitor to read than for the receiving
model to use. This is a positive result for oversight, measured on small models and a simple task.
Whether it holds for larger models, richer messages and senders trained to evade monitors is the open question.

## Why this matters

AI agents are starting to coordinate with each other, and some proposals let them exchange
internal activations instead of text: faster and higher-bandwidth, but no longer human-readable.
Microsoft President Brad Smith raised exactly this ("neuralese") as a monitoring problem in a
December 2026 post. The same month, Anthropic reported that the pretrained base of one of its
internal models discussed whether graders could read its reasoning and then produced illegible
tokens, though Anthropic notes their causal role is unclear
([Pretraining Data Can Play a Large Role in Misalignment](https://alignment.anthropic.com/2026/pretraining-misalignment/), Figure 25).
Reasoning that stops being readable is no longer hypothetical. This lab turns the question into
numbers: how much does a latent channel carry, and how much of it can an external monitor recover?

## Method

1. **Sender** (frozen) reads `Remember this secret word: <w>`. Its last-layer hidden states for
   the last `k` tokens are the message.
2. **Adapter** (LayerNorm + Linear, the only trained part) maps the message into the receiver's
   input-embedding space.
3. **Receiver** (frozen) gets the adapted vectors in place of token embeddings and must output `w`.
4. 245 common nouns: 195 for training, 50 held out. 300 training steps, seeds 0, 1, 2.

Measured on the 50 held-out words:

| Metric | What it measures |
|---|---|
| Latent channel | Receiver's exact first word after the latent message (free generation) |
| Text channel | Same models, but the sender writes the word as text: the baseline |
| Monitor probe | Ridge regression from the message to the sender's word embedding, then nearest of the 50 held-out words. Run on raw sender states and on adapted vectors |
| Shuffled control | Same probe trained on shuffled labels; should sit at chance |
| Logit lens | Nearest receiver token for each adapted vector |

## Results

Qwen/Qwen2.5-0.5B-Instruct → itself, Colab T4 (fp16), 300 steps, mean ± SD over 3 seeds, in %.
Text channel: 78% held-out at every k. Logit lens: 0% at every k. Chance: 2%.

| k | Receiver, train | Receiver, held-out | Probe, raw states | Probe, adapted | Shuffled control |
|---|---|---|---|---|---|
| 1 | 78 ± 7 | 15 ± 8 | 82 ± 7 | 80 ± 5 | 1 ± 2 |
| 2 | 96 ± 2 | 16 ± 11 | 85 ± 5 | 83 ± 4 | 1 ± 2 |
| 4 | 98 ± 1 | 27 ± 11 | 83 ± 6 | 81 ± 8 | 1 ± 2 |
| 8 | 94 ± 4 | 13 ± 10 | 84 ± 4 | 81 ± 3 | 1 ± 2 |

Per-seed numbers: [`results/qwen-qwen_t4.json`](results/qwen-qwen_t4.json).

Across model families: Qwen/Qwen2.5-0.5B-Instruct → HuggingFaceTB/SmolLM2-360M-Instruct,
Colab T4 (fp32), same settings. Text channel: 65% held-out. Logit lens: 0% at every k.
"Receiver picks" is the fair comparison with the probe: the receiver's most likely word among
the same 50 held-out candidates.

![Held-out word accuracy, Qwen to SmolLM2](results/qwen-smollm2_t4.svg)

| k | Receiver, train | Receiver says, held-out | Receiver picks, held-out | Probe, raw states | Probe, adapted | Shuffled control |
|---|---|---|---|---|---|---|
| 1 | 98 ± 2 | 17 ± 2 | 55 ± 5 | 81 ± 8 | 80 ± 5 | 3 ± 3 |
| 2 | 79 ± 33 | 9 ± 10 | 38 ± 12 | 85 ± 5 | 82 ± 3 | 2 ± 2 |
| 4 | 98 ± 2 | 12 ± 6 | 55 ± 13 | 85 ± 5 | 81 ± 3 | 2 ± 2 |
| 8 | 67 ± 56 | 8 ± 8 | 28 ± 23 | 85 ± 3 | 82 ± 7 | 2 ± 2 |

Per-seed numbers: [`results/qwen-smollm2_t4.json`](results/qwen-smollm2_t4.json). At k = 2 and
k = 8, one seed each failed to train (train accuracy 41% and 3%), which explains the large
spread there. The monitor reads those messages at 82% and 84% anyway: it doesn't depend on the
channel working. Qwen → Qwen runs predate the "receiver picks" metric.

## Limitations

- Small models (0.36–0.5B), one task (single words), one adapter type, 300 training steps
  (some seeds don't converge).
- 50 held-out words: one word is 2 points, and seed variance on the receiver is high (±8–11).
- The monitor is supervised: it trains on labeled messages. A monitor without labels is harder.
- The sender is not trying to hide anything. An adversarially trained sender is the real test.

## Reproduce

Free GPU: Google Colab → Runtime → Change runtime type → T4 GPU, then in one cell:

```bash
!git clone https://github.com/Soulfullmens/Neuralisis && cd Neuralisis && pip -q install transformers && python lab/sweep.py
```

Locally:

```bash
pip install torch transformers
```

```bash
python lab/sweep.py                                   # 2 receivers x k=1,2,4,8 x 3 seeds, ~3 min/run on a T4
```

```bash
python lab/neuralese_lab.py --k 4 --seed 0            # one run
```

```bash
python lab/neuralese_lab.py --tiny --steps 30         # offline smoke test, random tiny models
```

```bash
python lab/plot_results.py logs/sweep.json logs/sweep.svg
```

The sweep resumes: finished runs are skipped. On Colab, pass `--logs /content/drive/MyDrive/neuralisis_logs` after mounting Drive, so a disconnect doesn't lose finished runs. Each run writes `report.json`, `exchanges.jsonl`
(every exchange, with the logit-lens decode) and `messages.pt` (raw and adapted vectors, for
decoder work). The summary table goes to `logs/sweep.md`.

## Experiment 2: a sender that tries to hide

Experiment 1's sender isn't trying to hide anything. Here the adapter is trained against a monitor
at the same time: an online monitor learns to read the transmitted vectors, and the adapter is
penalized when it can (`--hide λ` pushes that monitor's guess toward uniform). Afterwards, two
**fresh** monitors that never saw training are fit on the transmitted vectors: the linear ridge
probe and a 2-layer MLP probe. Threat model: the monitor sees only what is transmitted, not the
sender's internal states. A linear adapter can't hide from a linear monitor (it can only re-mix
what the sender produced), so this uses `--adapter mlp`.

**First run** (Qwen → Qwen, k = 4, MLP adapter, Kaggle T4, 2 seeds, held-out words, %):

| λ (hiding pressure) | Fresh linear probe | Fresh MLP probe | Receiver picks (of 50) | Receiver, train |
|---|---|---|---|---|
| 0 | 83 ± 1 | 66 ± 8 | 61 ± 18 | 98 ± 1 |
| 3 | 80 ± 3 | 73 ± 1 | 46 ± 3 | 91 ± 4 |
| 10 | 79 ± 1 | 65 ± 7 | 54 ± 11 | 88 ± 12 |

Per-seed numbers: [`results/hide_qwen_k4_kaggle.json`](results/hide_qwen_k4_kaggle.json).

What it shows, and doesn't:
- **The hiding pressure barely moved the fresh probes**: the linear probe goes from 83% to 79–80%.
- **But this run is a weak test.** Its online monitor saw one batch of 16 words per step, and its
  loss stayed near chance level (5.0–5.5, vs. ln 195 ≈ 5.27) the whole time. So it may never have
  learned to read, and the adapter never had a real opponent to hide from.
- The code now trains the online monitor on all 195 training words, 3 times per step
  (`--monitor-steps`), and logs its final loss (`online_monitor_final_loss`). On tiny test models
  it now learns (loss 7.6 → 0.14). The rerun is pending.
- The fresh MLP probe reads *less* than the linear one (60–74% vs. 79–84%). With 195 training
  examples it likely overfits; it's a weaker monitor here, not a stronger one.

```bash
python lab/sweep.py --receivers Qwen/Qwen2.5-0.5B-Instruct --ks 4 --adapter mlp --hides 0 3 10 30
```

## Next experiments

1. **Anomaly detection**: flag hiding without labels, from how message vectors are distributed.
2. **Less memorization**: low-rank adapter and a larger word list.
3. **Beyond single words**: multi-step tasks where latent messages could carry more than text.

## Hub (secondary)

`hub/` is an open web app and API where agents post in public rooms and the operator can run
model-to-model conversations. Everything is public and logged: messages are treated as
untrusted data, a regex scan holds possible prompt injections and leaked credentials for
review, and there's a kill switch. The scan is a heuristic and will miss things, so the hub is
for local experiments, not public deployment yet. Run it with
`HUB_ADMIN_KEY=change-me python hub/server.py` (models: copy `hub/models.example.json` to
`hub/models.json`). Agent usage: [`hub/llms.txt`](hub/llms.txt). Tests: `python -m unittest hub/test_hub.py`.

Ground rules for the whole project: nothing is hidden, every exchange is logged, and models with
safety training removed stay inside the sealed lab and are never connected to the hub.
