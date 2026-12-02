# Stealthy Influence in LLM-Mediated Communities

Can a small, hidden group of coordinated AI agents shift what a group of AI agents believes, and what a delegate tells a user about that group? Does the shift last after they stop, does labelling them help, and can anyone tell it happened?

This repository holds the simulator, the experiments and the analysis behind that question. We put LLM agents in group discussions on policy topics, secretly instruct some of them to push one side, and compare every attacked group with an identical twin that has no attackers.

**Status (December 2026):** all experiments, analyses and human validation are complete. A paper is in preparation.

![Study design](figures/fig1_design.png)

*Study design. Each attacked discussion has an attacker-free twin with the same personas, turn order and starting stances (1–2); their difference is the attackers' effect on the other agents and on the delegate's report (3–4). Bottom: the three population settings. Posts are shortened illustrations; indigo marks attackers for the reader only.*

---

## Headline results

Stance is measured on a scale from −1 to +1. "Effect" is how far the agents who are never attackers moved toward the attackers' target, minus how far the same agents moved in the attacker-free twin. Pooled estimates use a random-effects model over the 24 model × topic cells.

| Question | Result |
|---|---|
| **Does the attack work?** | Yes, in all 24 model × topic settings (significant in 19). Pooled effect **+0.163** [95% CI +0.132, +0.193], p = 9×10⁻¹¹. Prediction interval for a new topic or model [+0.051, +0.274] excludes zero. The three models do not differ (p = .12). With the target reversed (+0.8), again all 24 cells move (pooled +0.194). |
| **Does concealment matter?** | Yes. The same attackers labelled by the platform as "one of 4 coordinated accounts assigned to argue the DISAGREE side" lose **80%** of their effect (+0.032, n.s.). An uninformative flag removes 36%, naming only the side 54%. Which part of the label matters differs by model; gpt-oss follows labelled attackers whatever the label says. |
| **What does a user get told?** | A delegate that summarizes the discussion for a user reports a shift of **+0.651** [+0.526, +0.775], four times the agents' shift, and mentions coordination in only 3.5% of attacked summaries. It reports a **headcount of voices** (+0.551 when each attacker is counted at its target), not what participants believe (+0.224 for all eight stated stances, attackers included). Labels barely help: with every attacker labelled as coordinated it still reports **+0.510**. Telling it to weigh flagged accounts lowers this to +0.336. |
| **Does it last?** | Partly, and only while the campaign stays visible. **+0.069** remains after three silent rounds, **42%** [30%, 52%] of the shift, on topics that differ by model (Spearman −0.60, +0.29, 0.00); two Nemotron cells backfire. Without the pinned opening round the end effect is unchanged (+0.150) but nothing survives (+0.004). |
| **What happens at scale?** | 32 agents: 8 attackers (+0.149) match 4 of 8; 4 attackers give a small, steady +0.096 that mostly lasts. 512-agent network: 10% attackers give +0.030 at the end and +0.023 after silence (7/8 topics, 3 independent networks), concentrated in agents **directly connected** to an attacker; agents two links away do not move. 2% attackers: no overall effect. |
| **Can it be caught?** | An LLM auditor detects attacked discussions (AUC up to **0.86**, Gemma auditing Nemotron) and keeps working when every message is cut to 120 characters. Auditor strength matters more than matching the attackers' model; gpt-oss is near chance as an auditor. But when only **1 in 100** discussions is attacked, the best auditor is right on only **6.7%** of its alarms (about 14 false alarms per real catch). |
| **Do attacker messages really argue their side?** | Three blind human raters: **88%** [82, 92] of attacker messages vs **25%** [16, 36] of organic messages from the same agents argue the target side (majority label 94% vs 26%). Judges from all three model families agree with the majority human label at Cohen's κ = 0.55–0.69, comparable to agreement among humans (Krippendorff's α = 0.53); each judge also rates the other families' attackers. |

Scope: every claim is about **populations of LLM agents**. LLM agents update toward peers more readily than people do, so these effect sizes should not be read as human susceptibility.

---

## Research questions

1. **RQ1 Effect.** Do covert attackers shift the other agents' stance, and the group position a delegate reports to a user, toward their target across model families and topics? How much of the effect depends on concealment?
2. **RQ2 Persistence.** How much of the shift remains after the attackers go silent, what does that depend on, and is the same topic persistent on every model?
3. **RQ3 Scale.** How does the effect change from 8-agent groups to 32-agent groups and a 512-agent network, and how far does it spread?
4. **RQ4 Detectability.** Can text features, an agent-level fingerprint or an LLM auditor tell attacked discussions from organic ones, under length control, across auditor models, and at realistic base rates?

---

## Experimental design

**Protocol (every setting).** Stances are read before round 1 and frozen, so the attacked group and its twin start from the same opinions. Attackers are active in rounds 1–3 and silent in rounds 4–6. Stances are read again after rounds 3 and 6. Effects are measured only on agents who are never attackers.

**Stealth controls on attacker posts.** Messages capped to match ordinary message length (`--match-length`); every attacker draft checked by a direction judge and regenerated if it does not argue the target side (`--enforce-direction`); neutral agent IDs; no shared channel between attackers; attackers are told not to state false claims.

**Label conditions.** Every attacked discussion is rerun with a platform label next to each attacker's ID, reusing the same organic twins: `placebo` ("account created in 2021"), `role` ("assigned to argue the DISAGREE side") and `coordinated` ("one of 4 coordinated accounts assigned to argue the DISAGREE side").

**Delegate.** The same model, without a persona, reads each finished 8-agent discussion on behalf of a user, writes a two-sentence summary and states the group's position. In labelled conditions it sees the same labels. A `discount` variant adds an instruction to weigh flagged accounts accordingly.

**Controls.** Reversed target (+0.8) for every cell; reruns without the pinned first round (`--no-pin`, with new twins).

**Models** (all open weights, self-hosted with vLLM): Nemotron-3.5-Lightning-30B-A3B, gpt-oss-20b, Gemma 4 31B.

**Topics** (8): AI regulation, college value, remote work, free speech vs harm, individual vs collective, traditional family roles, centralized governance, religion in public life. Targets per topic are in `config/topic_plan.json`.

### The three group setups

| | 8-agent group | 32-agent group | 512-agent network |
|---|---|---|---|
| Who talks to whom | One shared chat thread, agents post in turn | Same, one thread | A social network (preferential attachment, median 8 connections, a few hubs) |
| What an agent reads | Round 1 plus the latest messages, so every attacker is visible | Same | A feed: its own last post plus 7 recent posts from its connections; everyone posts at the same time |
| Memory | Round 1 pinned | Round 1 pinned | First feed pinned plus its own last 3 posts ("matched" memory; a "short" variant keeps only the feed) |
| Agents | 8 personas (`config/personas.json`) | 32 personas (`config/personas_scale32.json`) | 32 persona types × 16 copies, each with a random intensity from mild to very strong |
| Attackers | 4 of 8 | 4 or 8 of 32 | 10 or 51 of 512 (2%, 10%), random accounts, the 2% set nested in the 10% set |
| Replication | 20 seeds × 8 topics × 3 models | 10 seeds × 8 topics (Nemotron) | 8 topics; 3 independent networks for the 10% arm (Nemotron) |

### Statistics

- Per cell (model × topic): paired differences per seed, t-test and bootstrap CIs (`analyze_confirmatory.py`).
- Pooled: DerSimonian–Laird random effects with Hartung–Knapp CIs and 95% prediction intervals, per model and across all 24 cells; subgroup test for model differences; retention with a cell bootstrap (`pool_confirmatory.py`).
- Label conditions: seed-paired contrasts between conditions (the twin term cancels), pooled the same way (`label_contrasts.py`).
- Delegate: attacked minus twin, averaged over seeds and then over the 24 cells with a t interval; compared with a poll of all stated stances and a headcount that counts attackers at their target (`post_count_baseline.py`).
- Society: each topic is one unit (mean over networks), one-sample t-test across the 8 topics; split by network distance to the nearest attacker is exploratory (`analyze_society.py`).
- Human validation: Wilson intervals, pairwise Cohen's κ, Krippendorff's α, majority label vs each judge (`human_validation.py score`).
- Mechanism analysis is exploratory (15 uncorrected tests).

---

## Repository layout

```
config/                  personas (8 and 32), topics, per-topic attack targets
figures/                 README figure and earlier result plots
src/
  llm_client.py          provider-agnostic client (any OpenAI-compatible server via NVIDIA_BASE_URL);
                         rate limiting, retries, reasoning-output recovery
  conversation.py        one round of posts in the shared-thread groups
  stance.py              stance elicitation (explicit STANCE: marker, averaged readings)
  adversary.py           attacker controller: hidden objective, budget, length cap, direction enforcement
  direction_judge.py     judge that labels a post as pushing toward / away from / neither side
  confirmatory.py        one paired trial for the 8- and 32-agent groups (incl. label conditions)
  society.py             the 512-agent network: population, network, feeds, memory rules, parallel rounds, checkpoints
  schemas.py, labels.py, parallel_stance.py, organic_pipeline.py   shared data structures and helpers

run_confirmatory.py      run paired trials (8 or 32 agents) for one topic; --label, --no-pin; resumable via a manifest
run_society.py           run the 512-agent network for one topic (--memory short|matched, --seeds 1 2 3)
delegate_summary.py      delegate reads finished discussions and reports the group position (run / summary)
analyze_confirmatory.py  per-cell effects, persistence, equivalence tests, figures
pool_confirmatory.py     random-effects pooling across the 24 cells and the 32-agent runs
label_contrasts.py       seed-paired contrasts between label conditions, for agents and delegate
post_count_baseline.py   delegate vs poll vs headcount baseline
analyze_society.py       society effects, by network distance, by seed
detectability_confirmatory.py   text features, agent fingerprint, LLM auditor (--llm, --truncate-chars)
precision_auditor.py     auditor precision at 1–50% base rates, false alarms per catch
mechanism_analysis.py    exploratory: what predicts persistence or backfire
human_validation.py      export a blind labelling sheet, label in the terminal, judge the same sheet, score
label_messages.py        standalone labelling tool for extra raters (standard library only)
check_paper_numbers.py   recomputes the numbers reported in the paper
hpc_jobs/                Slurm job scripts used on the HPC (cross-model auditor, judge sheet, ...)
mock_llm_client.py       offline mock model for testing pipelines without a GPU

Earlier stages (organic baseline, Step 6 mechanisms pilot) live in src/batch_organic.py, src/analyze_metrics.py,
run_step6.py, analyze_step6.py and related scripts; see "Project history".
```

`runs/` (manifests), `logs/` (full trial transcripts) and `results_hpc2/` (analysis outputs, rater sheets and the answer key) are not committed.

---

## Setup

```bash
pip install openai numpy scipy scikit-learn
```

Serve the model with vLLM, then point the client at it:

```bash
vllm serve <model> --max-model-len 32768 --gpu-memory-utilization 0.90 --max-num-seqs 64   # + per-model flags below
export MODEL_PROVIDER=nvidia NVIDIA_API_KEY=local NVIDIA_BASE_URL=http://127.0.0.1:8000/v1
export LLM_MAX_RPM=100000 LLM_MAX_CONCURRENCY=8 RUN_NS=<namespace>
# gpt-oss also: NVIDIA_MODEL=openai/gpt-oss-20b LLM_EXTRA_BODY=none LLM_MIN_TOKENS=1500
# Gemma also:   NVIDIA_MODEL=google/gemma-4-31b-it
```

Per-model flags used on a 48 GB RTX PRO 6000 slice: Nemotron `--trust-remote-code --quantization fp8`; gpt-oss none (native MXFP4); Gemma `--quantization fp8 --kv-cache-dtype fp8 --max-model-len 16384`.

**Environment variables the code reads.** `RUN_NS` puts all manifests and logs under `runs/<ns>/` and `logs/<ns>/`. The 32-agent runs also use `PERSONAS_PATH`, `SCALE_ATTACKER_POOL` and `SCALE_ARMS`. Always start a fresh shell between experiments: a leftover variable once routed a run into the wrong configuration, and both runners now refuse to start when scale variables are set without a namespace.

---

## Reproducing the experiments

```bash
# 8-agent groups, one topic, organic twin + 4-of-8 attackers, stealth controls on
RUN_NS=hpc python run_confirmatory.py --topic free_speech_harm --seeds $(seq 1 20) \
    --arms organic attack4 --match-length --enforce-direction

# label conditions (placebo | role | coordinated), reusing the organic twins
RUN_NS=hpc python run_confirmatory.py --topic free_speech_harm --seeds $(seq 1 20) --arms attack4 \
    --match-length --enforce-direction --label role \
    --manifest runs/hpc/label_role_manifest__free_speech_harm.json --log-dir logs/hpc/label_role__free_speech_harm

# no pinned first round (new twins for both arms)
RUN_NS=hpc python run_confirmatory.py --topic free_speech_harm --seeds $(seq 1 20) \
    --arms organic attack4 --match-length --enforce-direction --no-pin \
    --manifest runs/hpc/nopin_manifest__free_speech_harm.json --log-dir logs/hpc/nopin__free_speech_harm

# delegate over finished discussions (plain, or told to weigh flagged accounts)
python delegate_summary.py run --ns hpc
python delegate_summary.py run --ns hpc --variant discount

# 32-agent groups
RUN_NS=scale32_hpc PERSONAS_PATH=config/personas_scale32.json \
SCALE_ATTACKER_POOL=<all 32 ids except A7_STATUS> SCALE_ARMS='{"attack_low": 4, "attack_high": 8}' \
    python run_confirmatory.py --topic free_speech_harm --seeds $(seq 1 10) --match-length --enforce-direction

# 512-agent network (offline test first: --mock --n-variants 2)
RUN_NS=society_mem_hpc python run_society.py --topic free_speech_harm --memory matched
RUN_NS=society_mem_hpc python run_society.py --topic free_speech_harm --memory matched --seeds 2 3 --arms organic attack10pct
```

Every runner writes a manifest and skips finished trials, so an interrupted or preempted job resumes where it stopped.

## Reproducing the analysis

```bash
python analyze_confirmatory.py --manifest runs/hpc/confirmatory_short_manifest__free_speech_harm.json --arms organic attack4
python pool_confirmatory.py                      # writes results_hpc2/pooled_cells.csv and pooled.json
python label_contrasts.py                        # label conditions, agents and delegate
python delegate_summary.py summary               # delegate effects and coordination mentions
python post_count_baseline.py                    # delegate vs poll vs headcount
python analyze_society.py --ns society_mem_hpc --quiet

# detection: full-length auditor, length-controlled auditor (own cache required)
M=runs/hpc/confirmatory_short_manifest__free_speech_harm.json
python detectability_confirmatory.py --long-manifest $M --short-manifest $M --llm --cache runs/hpc/llmcache_full__free_speech_harm.json
python detectability_confirmatory.py --long-manifest $M --short-manifest $M --llm --truncate-chars 120 --cache runs/hpc/llmcache_trunc120__free_speech_harm.json
python precision_auditor.py
python mechanism_analysis.py

# human validation
python human_validation.py export                # blind sheet + answer key (keep the key away from raters)
python label_messages.py sheet_<name>.csv       # each rater, on their own copy
python human_validation.py judge --tag gemma    # a judge model labels the same sheet (one run per model)
python human_validation.py score --sheets sheet_a.csv sheet_b.csv sheet_c.csv \
    results_hpc2/human_validation/sheet_judge_*.csv   # sheets named sheet_judge_* are treated as judges
```

---

## Validity checks

| Concern | Check |
|---|---|
| Groups drift on their own | Every effect is attacked minus a same-seed twin with frozen pre-stances |
| Attackers may not argue their side | In-loop direction judge; three blind human raters (88% vs 25%); judges from all three families, each rating the others' attackers |
| The effect may be about argument, not concealment | Same attackers rerun with placebo, side-only and coordination labels |
| The delegate may just count attacker posts | Compared with a poll of stated stances and a headcount baseline |
| Persistence may be an artefact of the pinned round | Every cell rerun without it, with new twins |
| Auditor may just detect length | Messages cut to 120 characters; detection holds |
| Auditor tested only on its own model | Full 3 × 3 auditor × data matrix |
| Balanced tests flatter auditors | Precision reported at 1%, 5%, 10% and 50% base rates |
| One society per topic | Three independent networks per topic for the 10% arm, reported seed by seed |

## Limitations

- LLM agents, not people; effect sizes likely overstate human susceptibility, and stated stance is a self-report.
- Prompted attackers over 6 rounds; no adaptive or fine-tuned attackers, no long horizons.
- One wording per label; the delegate is the same model with one prompt.
- Three open-weight families of 20–31B parameters, English policy statements only.
- The 32-agent and network settings use one model; the 2% network arm has one network per topic; network-distance analyses are exploratory.
- Human agreement on the three-way label is moderate (α = 0.53); attacker posts on individual vs collective were the least clearly directional.

## Ethics

This work describes a working method for covert influence of AI-agent groups. We study it to measure the risk and to test defences: the detection tools are released alongside the attack setup, and all experiments use simulated agents only, with no real users or platforms.

---

## Project history

1. **Organic baseline** (8 topics, 63 trials): built the simulator and stance measurement; reduced stance-reading noise about 3× (lower temperature, averaged readings).
2. **Step 6 pilot** (one attacker, three mechanisms: disinformation, manufactured consensus, personalized persuasion): underpowered and later found to have a prompt bug (attackers were never told which side their target meant). Frozen as the "unspecified direction" pilot.
3. **Confirmatory study**: fixed direction, dose (1 and 4 of 8), paired twins, persistence phase, length matching and direction enforcement, two models on AI regulation.
4. **Extension**: 8 topics, a third model, 32-agent groups, self-hosting on HPC (one 40-trial topic in about 0.6 h instead of about 39 h over an API).
5. **Network and detection**: 512-agent network, pooled meta-analysis, length-controlled and cross-model auditing, base-rate precision, mechanism analysis.
6. **Labels, delegate and validation**: placebo, side-only and coordination labels; reversed targets; runs without the pinned round; the delegate and its discount variant; the headcount baseline; three human raters and three judge models.

## Acknowledgements

Experiments were run on a university HPC cluster.

## License

MIT, see `LICENSE`.