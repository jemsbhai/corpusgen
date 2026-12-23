# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.8] — 2026-12-23

### Fixed

- Pinned the PuLP dependency to `>=2.7,<4` in the `optimization` and `full` extras. PuLP 4 removed the bundled CBC solver and the `PULP_CBC_CMD` API that the ILP selector relies on, which broke the ILP selection tests and the exact-solver path for new installs; the tested and supported configuration is the PuLP 3.3 series.

---

## [0.1.7] — 2026-08-11

### Changed

- Refreshed the PyPI, installation, optional-dependency, API, example, and contributor release documentation.
- Synchronized software creator names and ORCIDs with the Zenodo concept record referenced by the project DOI.
- Preserved all five creator names in generated PyPI Core Metadata and pinned the build backend for reproducible artifacts.
- Updated the documentation workflow to current Node 24-compatible GitHub Actions releases.
- Added documentation, changelog, and issue-tracker links to the published package metadata.
- Removed the unimplemented `neural-g2p` extra and the unused direct SciPy dependency from the `eval` extra.
- Carries forward the correction set documented under 0.1.6; version 0.1.6 was tagged on GitHub but was not uploaded to PyPI.

### Fixed

- Made `corpusgen generate --help` ASCII-safe for Windows consoles using legacy code pages.
- Corrected the rendered `corpusgen select --help` distribution example.

---

## [0.1.6] — 2026-08-11

### Added

- Cross-platform wheel smoke tests on Ubuntu, macOS, and Windows with real eSpeak NG integration.
- CLI support for PHOIBLE inventory sources and target distributions.

### Changed

- Migrated published package metadata to PEP 621 and refreshed the Poetry lock file.
- Pinned and checksum-verified the PHOIBLE snapshot used by the default cache.
- Expanded validation and actionable error reporting across public APIs and CLI commands.

### Fixed

- Correctness and termination edge cases in greedy, CELF, stochastic, distribution-aware, ILP, and NSGA-II selection.
- Phon-RL batching, variable-length response masking, PPO state alignment, atomic G2P scoring, SentencePiece boundaries, and checkpoint reporting.
- Repository and local generation behavior for dataset dictionaries, missing text columns, zero sample limits, automatic devices, and deterministic decoding.
- Evaluation aggregation for empty references, mismatched phoneme inputs, duplicate targets, and invalid numeric configuration.
- Windows eSpeak NG discovery and PHOIBLE cache diagnostics across inventory, evaluation, selection, and generation commands.

---

## [0.1.5] — 2026-03-29

### Changed

- Added language-aware G2P configuration to `PhoneticReward`.

### Fixed

- Replaced ASCII character decomposition in token-level and hierarchical phonetic rewards with real G2P, restoring coverage rewards for IPA targets.

---

## [0.1.4] — 2026-03-28

### Added

- Added language-aware G2P configuration to `TrainingConfig`.

### Fixed

- Replaced ASCII character decomposition in Phon-RL training with real G2P, restoring IPA target coverage.
- Corrected CUDA device-memory detection to use PyTorch's `total_memory` attribute.

---

## [0.1.3] — 2026-02-26

### Added

#### CLI: `corpusgen generate`
- Full command-line interface for corpus generation with three backends:
  - `--backend repository` (sentence pool with `--file` or `--dataset`)
  - `--backend llm_api` (LLM via litellm with `--model` and `--api-key`)
  - `--backend local` (HuggingFace transformers with `--device`, `--quantization`)
- Target inventory configuration: PHOIBLE-based with `--phonemes` for additive IPA symbols
- Coverage unit selection: `--unit phoneme|diphone|triphone`
- Priority weights: `--weights` (inline `p:2.0,b:1.5` or JSON file)
- Stopping criteria: `--target-coverage`, `--max-sentences`, `--max-iterations`, `--timeout`
- Output: `--format text|json`, `--output` file, `--candidates` per iteration

#### Built-in Scorers
- **NgramPhonotacticScorer** (`corpusgen.generate.scorers.phonotactic`):
  - Inventory-derived mode (PHOIBLE baseline with Laplace smoothing)
  - Corpus-trained mode via `from_corpus()` with G2P batch conversion
  - Configurable n-gram order (bigram/trigram)
  - `save()`/`load()` for JSON serialization and reproducibility
- **PerplexityFluencyScorer** (`corpusgen.generate.scorers.fluency`):
  - Lazy-loading causal LM (default: gpt2)
  - `from_model()` constructor for sharing model with LocalBackend (VRAM efficiency)
  - Normalized [0, 1] scores via `1 / (1 + log(perplexity))`
- CLI flags for multi-objective scoring:
  - `--coverage-weight`, `--phonotactic-weight`, `--phonotactic-scorer ngram`
  - `--phonotactic-corpus`, `--phonotactic-n`
  - `--fluency-weight`, `--fluency-scorer perplexity`, `--fluency-model`, `--fluency-device`

#### Guidance Strategies (CLI)
- `--guidance datg` with flat flags: `--datg-boost`, `--datg-penalty`, `--datg-anti-mode`, `--datg-freq-threshold`, `--datg-batch-size`
- `--guidance rl` with `--rl-adapter-path`
- `--guidance-config` JSON file (overrides flat flags)

#### HuggingFace Dataset Support
- `--dataset` for repository backend (e.g., `--dataset wikitext`)
- Options: `--text-column`, `--split`, `--max-samples`
- Mutually exclusive with `--file`

#### Custom Prompt Templates
- `--prompt-template` (inline string or file path) for llm_api and local backends
- Required `{target_units}` placeholder with validation

#### Model Sharing
- When fluency scorer model matches local backend model, model is shared via `from_model()` to avoid loading twice (saves VRAM)
- Backend built before scorer to enable early loading via `_ensure_loaded()`

#### Testing
- 11 slow integration tests for CLI (generate, inventory, evaluate) using real espeak-ng + PHOIBLE
- 27 fast unit tests for phonotactic scorer (including 5 persistence tests)
- 14 fast unit tests for fluency scorer (12 fast + 2 slow)
- 20 fast CLI tests for scorer, guidance, dataset, template, and model-sharing flags

---

## [0.1.1] — 2026-02-26

### Fixed

- Added the optional pymoo `Problem` compatibility stub so base imports work without pymoo installed.

---

## [0.1.0] — 2026-02-26

### Added

#### Phase 5 — Generation Module
- **Phon-CTG orchestration framework:**
  - `PhoneticTargetInventory`: dynamic target tracking with weighted priorities, standalone or wrap-existing-tracker modes
  - `PhoneticScorer`: composite scoring (coverage + phonotactic + fluency), peek and commit modes, batch scoring and ranking
  - `PhonotacticConstraint` ABC + `NgramPhonotacticModel`: add-k smoothed n-gram, fit from phonemes or raw text, serializable
  - `GenerationLoop`: iterative orchestration with `GenerationBackend` ABC, `StoppingCriteria` (target_coverage, max_sentences, max_iterations, timeout), `GenerationResult`, and progress callbacks
- **Three pluggable generation backends:**
  - `RepositoryBackend`: sentence pool selection, supports pre-phonemized, raw text + G2P, and HuggingFace datasets via `from_huggingface()`, with `mark_used()` deduplication
  - `LLMBackend`: multi-provider via litellm (BYO API key), configurable prompt templates, retry logic, rate limiting, automatic G2P of outputs
  - `LocalBackend`: HuggingFace transformers with lazy model loading, CUDA auto-detect, 4-bit/8-bit quantization via bitsandbytes, `guidance_strategy` hook
- **GuidanceStrategy ABC:** `prepare()` + `modify_logits()` interface for inference-time logit modification
- **Phon-DATG (logit steering):**
  - `AttributeWordIndex`: phonemizes entire vocabulary, builds bidirectional unit↔token ID index, supports attribute/anti-attribute token sets with "covered" and "frequency" modes
  - `LogitModulator`: stateless additive boost/penalty on logit tensors
  - `DATGStrategy(GuidanceStrategy)`: orchestrates lazy index build, dynamic attribute set computation, delegates to LogitModulator
- **Phon-RL (reinforcement learning with phonetic reward):**
  - `PhoneticReward`: composite reward function (coverage + phonotactic + fluency), sentence-level and token-level (hierarchical) modes, KL reference model support, normalized coverage
  - `PhonRLTrainer`: custom PPO implementation (Schulman et al., 2017) — no trl dependency. Includes `compute_gae`, `ppo_clip_loss`, `compute_kl_penalty`, `compute_log_probs_from_logits`. Supports static and dynamic prompt modes, step callbacks, PEFT/LoRA integration
  - `PhonRLStrategy(GuidanceStrategy)`: identity pass-through wrapper for fine-tuned models, optional PEFT adapter loading
  - `ValueHead`: lightweight nn.Module for PPO advantage estimation via GAE
  - `TrainingConfig`: full PPO hyperparameter configuration with validation
  - GPU auto-detection via `_detect_device()` with CUDA logging

#### Phase 1 — G2P Pipeline
- `G2PResult` dataclass: phonemes, diphones, triphones, unique_phonemes
- `G2PManager`: espeak-ng backend via phonemizer, batch processing, multi-dialect variant support, `supported_languages()`
- Helpful error messages when espeak-ng is not installed or `PHONEMIZER_ESPEAK_LIBRARY` is not set
- Smoke tests and G2P tests

#### Phase 2 — Evaluation & Inventory
- `CoverageTracker`: phoneme/diphone/triphone coverage tracking with frequency counts and sentence-level provenance
- `EvaluationReport`: three verbosity levels (minimal/normal/verbose), `to_dict()`, `to_json()`, `to_jsonld_ex()` export
- `SentenceDetail`: per-sentence coverage breakdown with new_phonemes attribution
- `evaluate()`: top-level API wiring G2P + CoverageTracker + EvaluationReport
  - Accepts `target_phonemes=None` (derive from corpus), explicit list, or `"phoible"` shortcut
  - Supports `unit="phoneme"`, `"diphone"`, or `"triphone"`
- `Segment` dataclass: 38 PHOIBLE distinctive features, allophones, marginal flag, segment class, glyph ID
- `Inventory` dataclass: computed properties for consonants, vowels, tones, marginal/non-marginal filtering, feature queries, summary statistics, `to_dict()` serialization
- `PhoibleDataset`: PHOIBLE CSV loader with download, caching (~24 MB at `~/.corpusgen/phoible.csv`), and query API
  - Lookup by ISO 639-3 or Glottocode, with optional source filtering
  - Default selection: largest inventory per language
  - `get_union_inventory()`: merge all inventories into maximally inclusive set
  - `get_inventory_for_espeak()`: espeak voice code → PHOIBLE inventory
  - Language search (case-insensitive partial match), `available_languages()`
  - Auto-load on first query (lazy loading)
- `EspeakMapping`: bidirectional espeak ↔ ISO 639-3 mapping
  - 131 espeak voice codes mapped to ISO 639-3
  - Macrolanguage resolution (e.g., `ms` → `zsm`, `sw` → `swh`)
  - Dialect grouping (e.g., `en-us`/`en-gb` → `eng`)
  - Bundled JSON at `corpusgen/data/espeak_iso_mapping.json`
- Top-level convenience API: `corpusgen.evaluate()`, `corpusgen.get_inventory()`

#### Testing
- 57 tests for `evaluate()`: return types, coverage invariants, derived inventory, sentence details, phoneme counts/sources, diphone/triphone units, edge cases, report usability, cross-component consistency, determinism
- 628 multilingual robustness tests across 40 languages and 12 language families
- 75 tests for `Segment` and `Inventory` data models
- 58 tests for `PhoibleDataset` loader with fixture CSV
- 38 tests for `EspeakMapping`
- 209 integration tests with real PHOIBLE data across 32 languages
- 31 wiring tests for convenience API

#### Phase 5 — Generation Module Tests
- ~100 tests for Phon-RL: reward (45), policy (25), value_head (22), trainer PPO math + wiring + slow integration
- Tests for Phon-CTG: targets, scorer, constraints, loop
- Tests for Phon-DATG: attribute_words, modulator, graph
- Tests for backends: repository, llm_api, local
- `@pytest.mark.slow` infrastructure: slow tests skipped by default, required before publication

#### Phase 3 — Selection Algorithms
- `SelectorBase` ABC: common interface for all selection algorithms with `_extract_units()`, `_extract_unit_list()`, `_weighted_gain()` shared helpers
- `SelectionResult` frozen dataclass: selected indices/sentences, coverage, covered/missing units, timing, algorithm-specific metadata
- `GreedySelector`: standard greedy Set Cover with ln(n)+1 approximation (Chvátal 1979)
- `CELFSelector`: Cost-Effective Lazy Forward optimization — identical results to greedy, up to 700× faster via submodularity-based lazy evaluation (Leskovec et al. 2007)
- `StochasticGreedySelector`: randomized subsampling achieving (1-1/e-ε) approximation in O(n·log(1/ε)) time (Mirzasoleiman et al. 2015)
- `ILPSelector`: exact optimal Set Cover via Integer Linear Programming using PuLP/CBC solver — ground-truth baseline for benchmarking (optional dependency: `pulp`)
- `DistributionAwareSelector`: KL-divergence minimization for frequency-distribution matching — addresses skewed coverage limitation of pure Set Cover
- `NSGA2Selector`: multi-objective Pareto optimization over coverage, sentence count, and optionally KL-divergence via pymoo (optional dependency: `pymoo`)
- All 6 selectors support optional `weights` parameter for weighted marginal gain
- `select_sentences()` top-level dispatcher: handles G2P, target resolution (`"phoible"` shortcut), and algorithm dispatch with `**algorithm_kwargs` pass-through
- Phoneme weighting strategies: `uniform_weights()`, `frequency_inverse_weights()`, `linguistic_class_weights()` (vowel/consonant classification via Unicode-based IPA analysis)
- Optional dependency groups: `corpusgen[optimization]` (pulp + pymoo), `corpusgen[full]` (all optional dependencies)
- 12 integration tests: end-to-end G2P → selection → evaluation pipeline, algorithm comparison, weighted selection, ILP optimality verification

### Infrastructure
- Project scaffold: `src/corpusgen/` layout with Poetry 2.3.2
- Apache 2.0 license
- GitHub repo: `jemsbhai/corpusgen`
- espeak-ng as core G2P backend (phonemizer wrapper)
- PHOIBLE 2.0 for phoneme inventories (3,020 inventories, 2,186 languages)
