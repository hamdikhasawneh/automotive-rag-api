# Final v5 evaluation

## Readiness

**Local Gradio workflow verified. Production readiness and the natural-answer objective were not demonstrated.** Enhanced mode invoked Qwen composition on all five targeted queries. None of the five drafts passed verification. The one bounded rerun also displayed fallback. The independent set exposed missed documented answers and a safety-critical omission in an Emergency Driving Stop System answer. Use the original manuals for operational and safety decisions.

## Architecture and final changes

- **Original v4** keeps the extractive selection path. **Hugging Face enhanced** uses requirement-aware retrieval, section ownership and coverage checks, then chooses direct evidence, controlled synthesis or abstention. Both modes preserve conversation history.
- The shared index combines local MiniLM embeddings and BM25 through RRF, then applies the local cross-encoder. Controlled planning arranges fact IDs. Eligible comparisons and explanations can generate fact-linked prose. MiniLM2 and deterministic checks validate the prose and preserve source provenance. Rejection leaves the controlled answer in place. Partial coverage is identified separately.
- The three prior live tests explicitly passed enhanced=False. The requirement-level comparison flag was local to retrieval. This session corrected the diagnostic caller, gated natural generation on the top-level synthesis decision, and verified each sentence independently inside flat segments.
- Headings for parent fact units come from document section metadata. Version checks separate explicitly labeled dotted versions from measurements and reject unsupported versions. The bounded correction allows independently attributable sentences in a mixed-vehicle segment while rejecting ambiguous ownership. MiniLM2 remains at entailment ≥ 0.90 and contradiction ≤ 0.05.
- Verified a 212-file pre-edit backup. Compared 188 non-runtime baseline files and found changes confined to five intended Python files before documentation. The acceptance key, code, corpus and vector files matched the freeze hashes; all five PDF hashes matched the corpus. Existing reports and benchmark records matched the backup. Work did not edit Original v4, Granite, other experiments, model assets or GitHub.

## Targeted Gradio tests

The [raw records](FINAL_V5_TARGETED_RESULTS.jsonl) include validated facts, exact raw drafts, exact displayed text, citations, MiniLM2 scores and rejection reasons. The [bounded rerun](FINAL_V5_TARGETED_RERUN.jsonl) is separate. All initial drafts finished below the cap. They were rejected on verification, not truncation.

| Question | Display and PDF assessment | Total |
|---|---|---:|
| BMW vs. Bronco assistance | Fallback. Both vehicles and shared capabilities are cited. Pre-Collision Assist retains the parent heading. The draft mixed vehicles and included an incorrect lane-keeping mode name. | 36.27 s |
| BMW Lane Keeping vs. Assisted Driving | Fallback. The displayed answer distinguishes departure intervention from active centering and preserves the above-40-mph condition. The draft failed qualification and evidence checks. | 25.15 s |
| Adaptive cruise across five vehicles | Fallback. Four vehicles have documented capabilities. Toyota is shown separately as context because its excerpt gives references and dependencies and omits the full ACC chapter. The displayed Mach-E answer still lacks the post-stop restart procedure. | 44.94 s |
| Bronco Brake Support vs. AEB | Fallback. The displayed answer preserves the light-pedal qualification and conditional AEB activation, both on PDF p. 25. The draft failed claim checks. | 13.06 s |
| Toyota driver duties | Fallback. The displayed answer uses the general safety warning and specific manual steering and pedal duties. The draft failed qualification and entailment checks. | 17.98 s |
| BMW vs. Bronco rerun | Fallback. The verifier checked four sentences before encountering unresolved vehicle ownership. No further tuning or reruns. | 22.43 s |

The drafts were sometimes more conversational. They did not consistently preserve component relationships, modality or qualifications. The results reflect both Qwen2.5:3B generation limitations and conservative verification. The repeated fallback does not establish that unrestricted prose is reliable.

## Independent acceptance

The [frozen key](FINAL_V5_ACCEPTANCE_KEY.json) contains the 15 new questions, independent PDF expectations and page numbers. The [exact displayed responses and audit records](FINAL_V5_ACCEPTANCE_RAW.jsonl) include citations, full retrieval and coverage, raw drafts, plans and timing. Cases 3 and 8 used the preceding conversation. The other questions started fresh.

| # | Question focus | Grade | Citation and quality assessment | Total |
|---:|---|---|---|---:|
| 1 | BMW Lane Change Assistant vs. Active Lane Change | Fully correct | BMW pp. 12–13 support both initiation methods. Complete, though more extractive and verbose than needed. | 22.44 s |
| 2 | BMW Emergency Stop, brake interruption | Incorrect abstention | No citation displayed. BMW p. 17 explicitly answers that braking will not interrupt it. | 0.15 s |
| 3 | BMW Emergency Stop follow-up at standstill | Incorrect or unsupported | BMW p. 17 is the right page, but the selected spans omitted hazard lights and the automatic emergency call. History inherited the feature without retrieving the requested outcome. | 16.77 s |
| 4 | Bronco roof rack load when moving and stationary | Fully correct | Bronco p. 24 supports both limits and the safety instructions. Clear but extractive. | 15.00 s |
| 5 | Bronco Rear Occupant Alert detection | Fully correct | Bronco p. 24 supports the negation and explains the rear-door monitoring. The direct answer is embedded in the excerpt. | 10.07 s |
| 6 | Bronco wireless charging position and end condition | Fully correct | Bronco p. 27 supports both requested facts. The renderer incorrectly flags a missing condition even though the excerpt says charging stops when full. | 13.02 s |
| 7 | Mach-E BlueCruise ignores distraction warnings | Incorrect abstention | No citation displayed. Mach-E p. 23 states that the vehicle eventually slows to a low speed. | 0.05 s |
| 8 | Mach-E BlueCruise follow-up, lane markings disappear | Incorrect abstention | No citation displayed. Mach-E p. 23 directs the driver to put their hands back on the wheel. | 0.09 s |
| 9 | Mach-E Auto Hold before towing or car wash | Fully correct | Mach-E p. 27 explicitly says to switch off Auto Hold before either. Shows more general context than needed. | 13.83 s |
| 10 | Porsche Lane Change Assist vs. BMW Blind Spot Detection | Correct but incomplete | Porsche p. 6 and BMW p. 16 support the comparison. Porsche indicator/turning details are missing. The answer includes settings and reports two unrequested coverage gaps. | 27.91 s |
| 11 | Porsche E-Hybrid charging cable release window | Incorrect abstention | No citation displayed. Porsche p. 20 gives a 20-second deadline after pressing release. | 0.05 s |
| 12 | Toyota LCA second turn-signal position | Fully correct | Toyota p. 20 states it may cancel and notify the driver by display and buzzer. Additional material makes the answer less direct. | 34.53 s |
| 13 | Toyota assistance unavailable after Emergency Driving Stop | Incorrect or unsupported | Toyota p. 24 is cited, but the answer omits the list: LTA, LCA if equipped, and Traffic Jam Assist if equipped. It adds less relevant p. 23 material instead. | 18.01 s |
| 14 | Porsche Lane Change Assist module replacement price | Correct abstention | The supplied guide gives no price. | 0.16 s |
| 15 | Toyota driver-monitor camera replacement cost | Correct abstention | The supplied excerpt gives no price. | 0.04 s |

**Totals:** 6 fully correct, 1 correct but incomplete, 2 incorrect or unsupported, 2 correct abstentions and 4 incorrect abstentions. Nine responses displayed citations. Manual/page references were consistent with cited material reviewed, but Q3 and Q13 show that a correct page can still fail to substantiate the requested answer. No independent answer displayed verified natural generation. Controlled fallback was **9/15** across all questions, or **9/9** where generation was attempted.

The dominant independent failures were requirement recognition and evidence selection, including actionable BlueCruise instructions, an event requested by a follow-up, and the Toyota unavailability list. Controlled fallback preserved many source qualifications but reproduced those coverage gaps. Wrong abstention is reported separately from correct abstention.

## Performance

Measured on the frozen independent run. P90 is the 14th ordered observation. Stage timings are from request records and use per-attempt denominators.

| Metric | Result |
|---|---:|
| Median / mean UI processing time | 13.02 s / 11.47 s |
| P90 / maximum | 27.91 s / 34.53 s |
| Retrieval mean, 15 requests | 0.26 s |
| Planning mean, 9 attempts | 1.81 s |
| Natural generation mean, 9 attempts | 16.36 s |
| Verification mean, 9 attempts | 0.51 s |
| Logged Qwen calls | 18, nine planning and nine generation |

Retrieval and MiniLM2 also perform local inference. Their individual model calls are not included in the Qwen call count. Natural generation was the largest timed component. Sampled Gradio process RSS peaked around 1.14 GiB. The Ollama executable sample did not capture the complete worker/backend or GPU footprint, so end-to-end inference RAM is unknown. No performance modifications were applied.

## Launch and verification scope

Existing Gradio launch and both actual UI inputs were retained. The enhanced Gradio path and two multi-turn sessions were exercised. Queue serialization and the pipeline lock were inspected; no simultaneous-load benchmark was added. Gradio binds to localhost with sharing disabled. Ollama uses the existing local loopback service. Transformers and the NLI/retrieval loaders use pinned local assets and offline settings. The optional Hugging Face backend was preserved and inspected without adding an inference benchmark. No external inference endpoint was used.

Start or keep the existing local Ollama service running, then use PowerShell:

```powershell
Set-Location '<project-root>\multi_manual_qwen\experiments\working_chatbot_v5'
& 'python' -B .\app.py --port 7867 --planner ollama
```

For the pinned local Hugging Face Qwen backend, replace `--planner ollama` with `--planner huggingface`. Open `http://127.0.0.1:7867`, select **Ask Vehicle Assistant**, then select **Original v4** or **Hugging Face enhanced**.
