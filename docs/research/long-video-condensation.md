# Condensing long videos (2 h podcast -> "2-minute" context) for an LLM agent

Status: literature review + mapping to `video_pipeline.py`. No code was changed.
Verification: every paper below was opened (arXiv/ACL Anthology page, or HTML full text where numbers are quoted). Three items (MMR, Truong & Venkatesh, textbooks other than SLP3) were confirmed only through search-result metadata because the publisher pages returned 403/timeouts; they are marked **[meta-only]**. Statements labelled *Inference* are my own reasoning, not claims from a source.

---

## 1. TL;DR - top 5 recommendations (ranked by accuracy gain x resource saving)

1. **Make the transcript the backbone, and give it structure: chapters + per-chapter extractive digest instead of the raw transcript.** Segment the transcript by embedding-similarity topic boundaries (TextTiling lineage: Hearst 1997; embedding version: Solbiati et al. 2021), then pick representative sentences per chapter with MMR / a submodular objective (Carbonell & Goldstein 1998; Lin & Bilmes 2011). Cost: a sentence-embedding model on CPU, seconds. This attacks the ~39.5k-token payload directly; target is 4-6k text tokens for 2 h. Evidence that transcripts carry the long-video signal: subtitles raised Gemini 1.5 Pro on Video-MME long videos 67.4 -> 77.4 (+10.0), but only +2.8 on short ones (Fu et al. 2024).
2. **Gate the visual pipeline by cheap signals; scan a low-resolution or keyframe-only stream.** Chaptering systems already show that speech-guided frame selection works: Chapter-Llama captions only ~10 frames per video on average and speech+captions beats speech-only (F1 29.9 vs 22.7 zero-shot; 42.6 vs 38.5 fine-tuned) (Ventura et al. 2025). For talking-head podcasts, measure visual change at 240p (your own bench: 9x faster) and skip OCR/captioning when the scene is static. Saves most of the 666 s frame-scan cost; zero accuracy loss expected for static content.
3. **Return a "map + on-demand detail" payload (agentic access) rather than everything.** Agent-style systems reach strong accuracy with few frames (VideoAgent: ~8.4 frames/video, 54.1% EgoSchema, 71.3% NExT-QA; Deep Video Discovery: 74.2% LVBench, 76.0% with transcripts) (Wang et al. 2024; Zhang et al. 2025). Add a `get_transcript_range(start, end)` tool next to `extract_video_frames`; the initial payload becomes an index.
4. **Add speaker turns (diarization) and put key quotes with timestamps in the payload.** Podcasts are two-voice; "who said it" is the most valuable cheap metadata and is invisible in a flat transcript. Diarization = pyannote-style models (Plaquet & Bredin 2023) - runs on T4/CPU. Key quotes selected by the same MMR pass give the agent verbatim evidence without the full text.
5. **Let the agent do the abstraction; do hierarchical summarization only if a server-side summary is required.** If summarizing, use hierarchical merging (higher coherence) rather than incremental updating (more detail, lower coherence) (BooookScore, Chang et al. 2024), and keep chapter digests extractive so there is no hallucination to audit. Position the most important content at the start/end of the payload (Liu et al. 2023, "Lost in the Middle").

---

## 2. Target design: "2-minute context" of a 2-hour podcast

"2 minutes" is best treated as a budget in tokens the agent must read once, plus pointers to drill down. A human reads ~500-600 words in 2 minutes (~800 tokens) - too small for faithful 2 h coverage; for an LLM agent a **4-6k-token text + ~1.5k image tokens** map is a defensible target (~8x smaller than the 39.5k + 7.1k now). Treat the exact figure as a tunable and validate (section 5).

**Payload contents (order matters; important items first/last):**

| Block | Content | ~Tokens |
|---|---|---|
| Header | title, duration, speakers (diarized labels, names from title/description), language, reliability flags | 150 |
| Chapters (12-20 for 2 h) | `[hh:mm:ss-hh:mm:ss] title` + 2-3 extractive "digest" sentences each (MMR-selected, speaker-tagged) | 2,000-3,000 |
| Key quotes (10-15) | verbatim, timestamped, speaker-tagged; selected by global MMR/submodular pass with a coverage term across chapters | 500-800 |
| Entities / terms | names, numbers, products, on-screen text that recurs (OCR, already deduplicated by `_strip_recurring_text`) | 300 |
| Visuals | 1 contact sheet of ~8-16 representative frames (one per chapter + face-containing frames), only if the video is not static; otherwise 1-2 frames | 800-1,500 (image) |
| Agent notes | how to drill down (tools), reliability caveats | 150 |

**Drill-down (agentic access):**
- `extract_video_frames(seconds)` - exists.
- `get_transcript_range(start, end, speaker?)` - new. Returns the verbatim text for a chapter or a window (also usable as a keyword/semantic `search_transcript(query)` returning top-k timestamped passages; retrieval-over-segments is the pattern in Video-RAG / DVD).
- The full transcript stays in the archive (`save_result` already persists results), not in the payload.

**Highlight selection (~2-minute skim)**: if a time-based skim is wanted (e.g. a list of 12-15 clips x 8-10 s), it is the same selection problem as key quotes: importance (per-sentence salience) + diversity/coverage (MMR/submodular) + boundary snapping to sentence/turn ends. Output as timestamp list, not rendered video.

---

## 3. Findings per research area

### 3.1 Long-transcript / podcast condensation

- **Podcast data & benchmark.** The Spotify Podcast Dataset has ~100K episodes, 47,000+ hours of audio with ASR transcripts (Clifton et al. 2020). The TREC 2020 Podcasts Track had a segment-retrieval and a summarization task; 15 teams, "deep learning was the dominant approach" (Jones et al. 2021). *Takeaway:* the established formulation is (a) retrieve the right 2-minute segment, (b) produce a short summary; both map to chapters + search tool.
- **Topic segmentation.** TextTiling segments by lexical-cohesion dips between adjacent windows (Hearst 1997). Supervised neural segmentation exists (Koshorek et al. 2018, trained on Wikipedia - domain gap for spoken text). Unsupervised BERT-embedding TextTiling for multi-speaker meeting transcripts reduced error 15.5% vs earlier unsupervised methods (Solbiati et al. 2021). *Inference:* embedding TextTiling is the right cost point for us (no training, CPU), with a minimum chapter length and an LLM-free title taken from the highest-salience sentence or left to the agent. Chapter-Llama shows chaptering with a fine-tuned 8B LLM reaches F1 45.3 on VidChapters-7M vs 26.7 prior SOTA, but it needs H100-class inference (30 min for 100 short videos on 4 H100s per the paper's appendix) - not our budget.
- **Chapter ground truth.** VidChapters-7M: 817K videos, 7M user-made chapters scraped from YouTube (Yang et al. 2023). *Inference:* YouTube creators' chapters, when present in `yt-dlp` info, are free ground truth for evaluating our boundaries.
- **Extractive selection.** MMR scores `lambda*relevance - (1-lambda)*max_sim_to_selected` (Carbonell & Goldstein 1998 [meta-only]); Lin & Bilmes (2011) define a class of submodular coverage+diversity objectives for summarization (the ACL page fetched had no abstract; the greedy-approximation and ROUGE-vs-MMR claims from memory are *unverified*). Peyrard (2019) gives a theory in which importance unifies redundancy, relevance and informativeness (information-theoretic) - a justification for "coverage + non-redundancy" scoring.
- **Abstractive/hierarchical.** Recursive summarization of chunks (Wu et al. 2021) and BooookScore's comparison: hierarchical merging gives higher coherence, incremental updating gives more detail but lower coherence (Chang et al. 2024). LLM-based summarization in these papers needs a strong LLM; for us the consuming agent already is one.
- **Position effect.** LLMs use information best at the beginning/end of a long context (Liu et al. 2023) - put chapters index and key quotes at the edges, not buried.
- **Evaluation.** Question-answering-based consistency (QAGS, Wang et al. 2020) is the model for our own "can an agent answer questions from the condensed form" metric. Weak evidence: QAGS targets factual consistency of short summaries, not coverage; adapt carefully.

### 3.2 Video summarization / skimming theory

- Classic taxonomy: video abstraction = static keyframes vs dynamic skims (Truong & Venkatesh 2007 [meta-only]); survey of deep summarizers (Apostolidis et al. 2021) states that concerns about annotation amount and evaluation-protocol suitability remain.
- **Benchmark critique (important).** On the two standard benchmarks, randomly generated summaries score comparable or better than SOTA, and in some leave-one-out settings better than human summaries; the video segmentation step affects F-score most (Otani et al. 2019). **Do not adopt SumMe/TVSum F-score as our metric.** Also, those datasets are short (minutes) edited/user videos, not 2 h podcasts - weak transfer.
- Language-guided scoring: CLIP-It scores frames by importance vs other frames and by relevance to a text query/auto-caption, one model for generic and query-focused summaries (Narasimhan et al. 2021). Query-focus is the bridge to the agent: the agent's question is the query.
- **Shot boundaries:** TransNet V2 is a learned shot detector with released weights (Souček & Lokoč 2020); *Inference:* for talking-head content, shot detection is nearly irrelevant - boundaries come from speech/topic, not from pixels.
- **What makes a skim representative** (*synthesis*): coverage (every chapter represented), diversity (no near-duplicates), salience (content-bearing), and boundary quality (clean cuts). These are exactly the MMR/submodular terms; evaluate them directly (section 4) rather than through F-score.

### 3.3 Multimodal long-video understanding for LLM agents

- **Captions + LLM works.** LLoVi: dense short-clip captions fed to an LLM; asking the LLM to summarize noisy captions first, then answer, "significantly" boosts accuracy; 50.3% on EgoSchema (+18.1 abs) (Zhang et al. 2024). *Caveat:* captions of egocentric action videos, not talking heads.
- **Auxiliary text beats raw frames cheaply.** Video-RAG feeds ASR + OCR + object text alongside frames, training-free, gains on Video-MME/MLVU/LongVideoBench (Luo et al. 2025). The abstract gives no per-source ablation - we cannot claim OCR vs ASR split.
- **Subtitles matter more as videos get longer:** Video-MME (Fu et al. 2024) Table 4, Gemini 1.5 Pro: short 81.7 -> 84.5, medium 74.3 -> 81.0, long 67.4 -> 77.4.
- **Agentic retrieval:** VideoAgent iteratively retrieves only needed frames (~8 per video) (Wang et al. 2024); Deep Video Discovery does agentic search over segmented clips with search tools, 74.2% on LVBench, 76.0% with transcripts (Zhang et al. 2025). Both: ~10 targeted looks beat dumping everything.
- **Keyframe selection under a token budget:** AKS balances query relevance and temporal coverage (Tang et al. 2025). LLaMA-VID compresses each frame to 2 tokens (Li et al. 2023) - relevant if we ever embed frames locally; for a third-party agent we only control image count and resolution.
- **Talking heads:** I found no paper that isolates "podcast/talking-head" long-video QA; the nearest evidence is the subtitle effect above and the speech-vs-caption ablation in Chapter-Llama (speech-only zero-shot 22.7 vs captions-only 12.6). *Inference:* for talking-head content, speech >> visuals; visuals add value for slides, screen shares and identity (faces) only.

### 3.4 Cheap signals and low-cost methods

- **Audio can steer visual cost:** Listen-to-Look previews audio to choose which frames to process, state-of-the-art accuracy *and* speed across four action datasets (Gao et al. 2020; no absolute compute figures on the abstract page).
- **Compressed-domain features:** using motion vectors/residuals from the H.264 stream gave ~4.6x speedup vs Res3D and ~2.7x vs ResNet-152 for action recognition (Wu et al. 2018) - evidence that avoiding full decode is a recognized strategy. Practical analogue (*engineering, not from a paper*): decode only keyframes (I-frames) or a low-resolution stream; your bench already shows 240p is 9x faster.
- **Diarization:** neural end-to-end diarization with powerset classification improves overlapped speech and removes a threshold hyperparameter (Plaquet & Bredin 2023, Interspeech). Turn structure -> dialog/monologue detection, speaker-attributed quotes, and a "who is on screen" prior.
- **ASR cost:** Distil-Whisper: 5.8x faster, 51% fewer parameters, within 1% WER OOD (Gandhi et al. 2023). Your large-v3-turbo run (174 s for 2.4 h) is already cheap; ASR is not the bottleneck. Original Whisper: Radford et al. 2022.
- **Static detection (*inference*):** if mean frame-difference at 240p stays under threshold for >X% of the video and OCR text density is low, classify as "talking-head/static"; skip OCR + Florence caption except at chapter starts.

### 3.5 Theory books / textbooks (chapter-level)

- **Manning, Raghavan, Schütze, *Introduction to Information Retrieval* (CUP 2008):** Ch. 8 evaluation (precision/recall, relevance judgments - basis for our retrieval/QA evaluation), Ch. 16-17 flat and hierarchical clustering (for grouping sentences into topics) [chapter numbers confirmed via publisher listing; section titles not re-checked; **meta-only**]. Free online at nlp.stanford.edu/IR-book (timed out when fetched).
- **Jurafsky & Martin, *Speech and Language Processing*, 3rd ed. draft:** Ch. 11 "Information Retrieval and RAG"; Ch. 16 "Automatic Speech Recognition"; Ch. 25 "Discourse Coherence" and Ch. 26 "Conversation and its Structure" (relevant to topic/turn structure) - chapter list verified on the book's site. The page does not mention summarization or Whisper.
- **Nenkova & McKeown, "Automatic Summarization", *Foundations and Trends in IR* 5(2-3):103-233, 2011:** survey of extractive and abstractive methods and evaluation [bibliographic data confirmed via search; publisher page 403; **meta-only**].
- **Cover & Thomas, *Elements of Information Theory*, 2nd ed. (Wiley 2006), Ch. 10 Rate Distortion Theory:** the formal frame for "compress to budget R with minimal distortion"; summarization as rate-distortion where distortion = lost answerable information [chapter confirmed via search; **meta-only**]. Peyrard 2019 is the NLP-native version.
- **Truong & Venkatesh 2007** (above) is the standard multimedia survey for video abstraction.

---

## 4. Mapping to this codebase

Current flow (`video_pipeline.py`): `extract_visual_context` (scene detection, OCR, Florence) -> `transcribe_audio_detailed` -> `_build_timeline` (attaches speech segments to the scene on screen) -> payload. `_build_timeline` puts the *whole* transcript into scene entries, which is why the payload is ~39.5k tokens.

| # | Change | Where | Expected effect | Cost / risk | Measure |
|---|---|---|---|---|---|
| 1 | **Chapter segmentation + digest**: embed transcript windows (small sentence-embedding model, CPU), detect boundary dips, min length ~3-5 min for long videos; pick digest sentences with MMR | new `_chapters(segments)` after transcription; replaces transcript-in-timeline for long videos (keep full text in archive) | text payload 39.5k -> ~5k (-85%); agent still sees structure | + <20 s CPU, + one small dependency; risk: bad boundaries or lost facts (mitigate: drill-down tool, flag in notes) | payload tokens; chapter boundary F1 vs YouTube chapters (tolerance e.g. +-30 s); QA accuracy (below) |
| 2 | **Key quotes**: global submodular/MMR selection with chapter-coverage constraint, speaker-tagged | same function | verbatim evidence at ~600 tokens | low; risk: favors long/generic sentences - add length cap | quote recall of QA answers |
| 3 | **Static/talking-head gate**: run frame-diff on a 240p stream (or keyframes only) first; if static, skip OCR/Florence except per chapter | start of `extract_visual_context` (frame scan 666 s is the bottleneck) | wall 712 s -> estimated ~100-200 s for podcasts (scan is ~9x faster per your bench; Whisper 174 s unchanged) - *estimate, must be measured* | low; risk: misclassify a slide-heavy talk as static (use OCR density check on sampled frames) | wall time, per-stage timing, OCR text recall on slide set |
| 4 | **Diarization** (pyannote-style) | after transcription; merge into segments | speaker-tagged chapters/quotes | GPU/CPU minutes for 2 h; extra model download and HF token licence for pyannote models - verify; risk: speaker-label errors | DER on a hand-labelled 10-min slice; resource peaks |
| 5 | **`get_transcript_range` / `search_transcript` tools** | `main.py` (`@mcp.tool`), read from archive | agent drills into any chapter at ~1k tokens/min of speech | low | on-demand-tokens-to-answer |
| 6 | **Face-aware representative frames**: you already have `_face_detector` and `_pick_detail_frames`; pick one frame per chapter preferring faces + sharpness (`_frame_quality`) | `_pick_detail_frames` | identity context (Objective 1) at fixed image budget | low | image tokens; human spot check |
| 7 | **Drop per-scene captions for static videos; caption per chapter** | caption step | removes repetitive captions | low | caption-token share of payload |
| 8 | *Optional*: server-side abstractive chapter titles/summaries with a small instruct LLM (e.g. 7-8B quantized) | after #1 | nicer titles | heavy for T4 + latency; hallucination risk; recommend deferring - let the agent title chapters from digests | human/agent preference; faithfulness (QAGS-style) |

**Existing eval hooks** (`eval/run_eval.py`): wall time and stage timings, WER vs manual subtitles (jiwer), `text_tokens_est` and `image_tokens_est`, resource peaks. Keep them; add:

**New condensation metrics**
1. **QA-based evaluation (primary):** for each test video, build 20-30 questions from the *full* subtitle text covering early/middle/late parts (LLM-generated, human-spot-checked; include "who said X", numbers, and visual questions for slide videos). Give an LLM agent only the condensed payload (+ tools allowed or not, two variants) and score answers. Report accuracy, tokens consumed, and number of tool calls. QAGS (Wang et al. 2020) is the conceptual precedent.
2. **Chapter coverage / boundary F1** vs YouTube chapters where they exist (VidChapters-style) and vs manual labels otherwise; plus *coverage* = share of chapters having >=1 quote/digest sentence.
3. **Compression ratio and information density:** payload tokens / transcript tokens; QA accuracy per 1k tokens.
4. **Redundancy:** mean pairwise embedding similarity among selected sentences (should drop vs head-of-transcript baseline).
5. **Baselines to beat:** (a) full transcript, (b) uniform-in-time sampling of sentences at the same token budget, (c) first-N tokens. If the method does not beat (b), the complexity is not justified. This also addresses the Otani et al. random-baseline lesson.
6. **Resource:** wall time per stage, peak RAM/VRAM (existing), plus cost of the added models.

---

## 5. Open questions / to validate experimentally

1. Is ~5k text tokens enough? Sweep the budget (2k, 5k, 10k, 20k) and plot QA accuracy; the knee defines "2 minutes".
2. Chapter granularity for 2 h: 8 vs 15 vs 25 chapters; minimum length; does embedding TextTiling suffice on interview speech (many digressions) or is a small LLM boundary pass needed? Validate against YouTube chapters of the Lex Fridman episode.
3. Does the static gate hurt any visual content in the test set (slides in a podcast, B-roll, screen shares)? Use the existing slide-talk video as the negative control.
4. Diarization cost on T4 vs CPU for 2.4 h and licence/token requirements for the models; is turn-structure-from-VAD sufficient as a cheaper fallback?
5. Does YouTube auto-subtitle (when used instead of Whisper) harm digest quality compared with Whisper at 7.4% WER? (Measure QA accuracy with both.)
6. Face-aware frames: does identity information in images actually improve the agent's answers (Objective 1)? Needs an identity-dependent question set.
7. Weak evidence flags: no source isolates talking-head podcasts; Video-MME/LVBench results are for proprietary or large models and may not transfer to a given agent; SumMe/TVSum are unreliable for judging; numbers for Distil-Whisper/compressed-domain speedups come from other tasks/hardware.
8. Is server-side abstraction ever worth it? Compare agent-side abstraction (from digests) against precomputed hierarchical summaries on QA accuracy and total tokens.

---

## 6. References (opened and verified unless marked)

**Papers**
- Hearst, M. A. (1997). TextTiling: Segmenting Text into Multi-paragraph Subtopic Passages. *Computational Linguistics* 23(1):33-64. https://aclanthology.org/J97-1003/
- Carbonell, J., Goldstein, J. (1998). The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries. *SIGIR '98*, pp. 335-336, DOI 10.1145/290941.291025. https://www.cs.cmu.edu/~jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf **[meta-only: confirmed via search results/dblp]**
- Lin, H., Bilmes, J. (2011). A Class of Submodular Functions for Document Summarization. *ACL 2011*, pp. 510-520. https://aclanthology.org/P11-1052/
- Peyrard, M. (2019). A Simple Theoretical Model of Importance for Summarization. *ACL 2019*, pp. 1059-1073. https://aclanthology.org/P19-1101/
- Koshorek, O., Cohen, A., Mor, N., Rotman, M., Berant, J. (2018). Text Segmentation as a Supervised Learning Task. *NAACL 2018*. https://arxiv.org/abs/1803.09337
- Solbiati, A., Heffernan, K., Damaskinos, G., Poddar, S., Modi, S., Calì, J. (2021). Unsupervised Topic Segmentation of Meetings with BERT Embeddings. arXiv:2106.12978. https://arxiv.org/abs/2106.12978
- Clifton, A., Pappu, A., Reddy, S., Yu, Y., Karlgren, J., Carterette, B., Jones, R. (2020). The Spotify Podcast Dataset. arXiv:2004.04270. https://arxiv.org/abs/2004.04270
- Jones, R., Carterette, B., Clifton, A., Eskevich, M., Jones, G. J. F., Karlgren, J., Pappu, A., Reddy, S., Yu, Y. (2021). TREC 2020 Podcasts Track Overview. *TREC 2020*. https://arxiv.org/abs/2103.15953
- Wu, J., Ouyang, L., Ziegler, D. M., Stiennon, N., Lowe, R., Leike, J., Christiano, P. (2021). Recursively Summarizing Books with Human Feedback. arXiv:2109.10862. https://arxiv.org/abs/2109.10862
- Chang, Y., Lo, K., Goyal, T., Iyyer, M. (2024). BooookScore: A systematic exploration of book-length summarization in the era of LLMs. *ICLR 2024*. https://arxiv.org/abs/2310.00785
- Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., Liang, P. (2023/2024). Lost in the Middle: How Language Models Use Long Contexts. *TACL*. https://arxiv.org/abs/2307.03172
- Wang, A., Cho, K., Lewis, M. (2020). Asking and Answering Questions to Evaluate the Factual Consistency of Summaries (QAGS). *ACL 2020*. https://arxiv.org/abs/2004.04228
- Otani, M., Nakashima, Y., Rahtu, E., Heikkilä, J. (2019). Rethinking the Evaluation of Video Summaries. *CVPR 2019*. https://arxiv.org/abs/1903.11328
- Apostolidis, E., Adamantidou, E., Metsai, A. I., Mezaris, V., Patras, I. (2021). Video Summarization Using Deep Neural Networks: A Survey. *Proc. IEEE*. https://arxiv.org/abs/2101.06072
- Narasimhan, M., Rohrbach, A., Darrell, T. (2021). CLIP-It! Language-Guided Video Summarization. *NeurIPS 2021*. https://arxiv.org/abs/2107.00650
- Souček, T., Lokoč, J. (2020). TransNet V2: An effective deep network architecture for fast shot transition detection. arXiv:2008.04838. https://arxiv.org/abs/2008.04838
- Yang, A., Nagrani, A., Laptev, I., Sivic, J., Schmid, C. (2023). VidChapters-7M: Video Chapters at Scale. *NeurIPS 2023 Datasets & Benchmarks*. https://arxiv.org/abs/2309.13952
- Ventura, L., Yang, A., Schmid, C., Varol, G. (2025). Chapter-Llama: Efficient Chaptering in Hour-Long Videos with LLMs. *CVPR 2025*. https://arxiv.org/abs/2504.00072
- Zhang, C., Lu, T., Islam, M. M., Wang, Z., Yu, S., Bansal, M., Bertasius, G. (2024). A Simple LLM Framework for Long-Range Video Question-Answering (LLoVi). *EMNLP 2024*. https://arxiv.org/abs/2312.17235
- Wang, X., Zhang, Y., Zohar, O., Yeung-Levy, S. (2024). VideoAgent: Long-form Video Understanding with Large Language Model as Agent. arXiv:2403.10517. https://arxiv.org/abs/2403.10517
- Zhang, X., Jia, Z., Guo, Z., Li, J., Li, B., Li, H., Lu, Y. (2025). Deep Video Discovery: Agentic Search with Tool Use for Long-form Video Understanding. *NeurIPS 2025*. https://arxiv.org/abs/2505.18079
- Luo, Y., Zheng, X., et al. (2025). Video-RAG: Visually-aligned Retrieval-Augmented Long Video Comprehension. *NeurIPS 2025*. https://arxiv.org/abs/2411.13093
- Fu, C., Dai, Y., Luo, Y., et al. (2024). Video-MME: The First-Ever Comprehensive Evaluation Benchmark of Multi-modal LLMs in Video Analysis. arXiv:2405.21075. https://arxiv.org/abs/2405.21075
- Tang, X., Qiu, J., Xie, L., Tian, Y., Jiao, J., Ye, Q. (2025). Adaptive Keyframe Sampling for Long Video Understanding. *CVPR 2025*. https://arxiv.org/abs/2502.21271
- Li, Y., Wang, C., Jia, J. (2023). LLaMA-VID: An Image is Worth 2 Tokens in Large Language Models. arXiv:2311.17043. https://arxiv.org/abs/2311.17043
- Gao, R., Oh, T.-H., Grauman, K., Torresani, L. (2020). Listen to Look: Action Recognition by Previewing Audio. *CVPR 2020*. https://arxiv.org/abs/1912.04487
- Wu, C.-Y., Zaheer, M., Hu, H., Manmatha, R., Smola, A. J., Krähenbühl, P. (2018). Compressed Video Action Recognition. *CVPR 2018*. https://arxiv.org/abs/1712.00636
- Plaquet, A., Bredin, H. (2023). Powerset multi-class cross entropy loss for neural speaker diarization. *Interspeech 2023*, pp. 3222-3226. https://arxiv.org/abs/2310.13025
- Gandhi, S., von Platen, P., Rush, A. M. (2023). Distil-Whisper: Robust Knowledge Distillation via Large-Scale Pseudo Labelling. arXiv:2311.00430. https://arxiv.org/abs/2311.00430
- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2022). Robust Speech Recognition via Large-Scale Weak Supervision. arXiv:2212.04356. https://arxiv.org/abs/2212.04356
- Truong, B. T., Venkatesh, S. (2007). Video abstraction: A systematic review and classification. *ACM TOMCCAP* 3(1). DOI 10.1145/1198302.1198305. https://dl.acm.org/doi/10.1145/1198302.1198305 **[meta-only: publisher page 403; confirmed via dblp/search]**

**Books / surveys**
- Manning, C. D., Raghavan, P., Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. https://nlp.stanford.edu/IR-book/ (Ch. 8, 16, 17) **[meta-only]**
- Jurafsky, D., Martin, J. H. *Speech and Language Processing*, 3rd ed. (draft). https://web.stanford.edu/~jurafsky/slp3/ (Ch. 11, 16, 25, 26) - chapter list verified.
- Nenkova, A., McKeown, K. (2011). Automatic Summarization. *Foundations and Trends in IR* 5(2-3):103-233, DOI 10.1561/1500000015. https://nowpublishers.com/article/Details/INR-015 **[meta-only]**
- Cover, T. M., Thomas, J. A. (2006). *Elements of Information Theory*, 2nd ed., Wiley, Ch. 10 Rate Distortion Theory. **[meta-only: chapter confirmed via search]**
