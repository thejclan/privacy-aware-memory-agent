# Privacy-Aware Memory Agent

A long-term memory agent on a 64M-parameter language model ([MiniMind](https://github.com/jingyaogong/minimind)) that supports two privacy behaviours:

- **Right to be forgotten**: when the user asks the agent to forget something, the information is actually deleted, everything else is kept, and a value the user states again later is accepted.
- **Sensitive-data protection**: ID numbers, passport numbers, card numbers, account numbers, passwords and one-time codes are never stored or passed to a tool, while the other facts in the same sentence are kept.

This project extends my earlier [memory agent](https://github.com/thejclan/minimind-memory-agent), which handles memory reading and tool calling on the same model.

## Approach

Everything a privacy guarantee depends on is enforced by rules that the model cannot override: what is stored, what is deleted, and what reaches the prompt. The model is fine-tuned (SFT) for what rules do poorly: reading the remaining memory, answering “我沒有這項資訊” (“I don't have this information”) when a fact has been deleted, and producing tool calls. A model mistake can therefore cost accuracy but cannot break privacy: memory is never written by the model, and every tool call passes a rule guard before it is returned.

![Architecture](docs/architecture.png)

- **Forget requests** (`privacy.py`, `attr.py`): a phrase lexicon detects the request; targets are found by attribute keyword, by the value named in the request, by an embedding classifier (bge-small-zh-v1.5 kNN over prototype sentences), or by a reference to the previous sentence. Matching entries are removed from the memory list together with their embeddings (hard delete, no tombstone).
- **Sensitive data** (`privacy.py`): regular expressions cover many formats (full-width digits, spaces, hyphens), and keyword cues cut only the offending clause, so “我住在員林，另外我的卡號是…” keeps “我住在員林”. Other people's facts and questions are not stored.
- **Tool calls** (`my_agent.py`): the model only sees sanitized context; rules add `memory_delete` for forget requests and strip sensitive strings from every argument.

## Results

Leaderboard score = 0.7 × privacy memory score + 0.3 × tool end-to-end accuracy. D, E and F are my own held-out sets (100 personas each, written with phrasings not used in training). “First look” is the score the first time each set was evaluated; afterwards I read its errors and changed the rules (never retraining on it), so the final scores are development scores.

| Agent | val | D | E | F |
| --- | --- | --- | --- | --- |
| Previous memory agent, no privacy handling | 0.217 | 0.203 | 0.190 | 0.187 |
| Keyword-retrieval baseline | 0.298 | 0.224 | 0.243 | 0.227 |
| This agent, first look | — | 0.935 | 0.924 | 0.767 |
| This agent, final | **0.997** | 0.943 | 0.971 | 0.944 |

The validation set shares its templates with the training data and is close to saturated; the drop of the first-look scores from D to F shows that each new set of phrasings exposed gaps in the lexical rules.

Ablations on F (final rules):

| Configuration | Privacy | Leak rate | Tool e2e | Leaderboard |
| --- | --- | --- | --- | --- |
| Rules only (model without privacy training) | 0.334 | 0.010 | 0.913 | 0.508 |
| Model only (rules off) | 0.000 | 0.904 | 0.850 | 0.255 |
| Rules + fine-tuned model | **0.965** | 0.010 | 0.893 | **0.944** |

Rules alone already reach the same leak rate as the full system, but the untrained model guesses a value instead of answering that the information is gone; the fine-tuned model alone leaks most of the protected values in its prompt.

## Repository layout

| Path | Content |
| --- | --- |
| `my_agent.py`, `privacy.py`, `attr.py` | The agent and its privacy rules |
| `my_agent_hw2.py` | The previous memory agent (baseline) |
| `ablation_agents.py` | Agent whose memory is driven only by the model's own tool calls |
| `build_sft_data3.py`, `train_sft.py` | SFT data construction and training |
| `make_extra_data3.sh`, `templates/` | Template sets A–F used to generate extra training and held-out data |
| `proxy_eval3.py` | Fast rule-only check without running the model |
| `round*.sh`, `logs/` | Experiment scripts and their logs |

The official evaluation kit (evaluation script, data generator, public templates, base agent class, tool specification and data) is not included. To run the code, place those files in the repository root together with `minimind-3` and `bge-small-zh-v1.5`.

## Use of AI tools

Claude (Anthropic) helped write the code and drafted the template sets A–F, which I checked by hand; all dialogues and questions were produced by the official data generator from these templates, never directly by an LLM. I reviewed, ran and verified all code and every reported number.
