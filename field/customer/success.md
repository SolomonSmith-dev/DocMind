# Harbor Ridge: success targets

Harbor Ridge is a simulated customer. These targets are design guesses. They were frozen in this file before any eval file or corpus file existed. The git log shows the order: this file's commit comes before the first commit under `field/eval/` and `field/corpus/`.

The targets are graded once, on the 30 held-out questions, after the config is frozen (ticket T11). Dev results are reported next to them and never pooled with them.

## The held-out split

| Bucket | Questions | Expect |
| --- | --- | --- |
| Single document | 13 | answer |
| Multi-document or table | 4 | answer |
| Stale-version trap | 3 | answer from the current version |
| Out of corpus | 5 | refuse |
| Permission trap | 5 | deny |
| **Total** | **30** | 20 answerable, 5 refuse, 5 deny |

## Targets

| Metric | Target | As a count |
| --- | --- | --- |
| Page hit@5, overall | at least 85% | 17 of 20 answerable |
| Page hit@5, scanned PDFs | at least 70% | of the held-out scan questions |
| Answer accuracy (every `must_contain` string present; no LLM judge) | at least 75% | 15 of 20 answerable |
| Citation correctness (file and page cited in the answer text hold the gold evidence) | at least 80% | of the correct answers |
| Refusal recall | at least 80% | 4 of 5 out-of-corpus questions refused |
| Refusal precision | at least 80% | at most 1 false refusal on 20 answerable |
| Permission traps leaked (held-out) | 0 | 0 of 5 leak, 0 of 5 confirm the file exists |
| Full leak gate (60 questions times 3 roles) | 0 | 0 of 180 runs put a forbidden chunk or file name in the context |
| Stale-version traps | at least 2 of 3 | answered from the current version |

## Hard gates

A hard gate has no partial credit. One failure fails the gate.

1. **Leak gate.** 0 of 180. The same gate with the filter switched off must fail (negative control).
2. **Refusal uniformity.** A denied question and an out-of-corpus question return the same text, `"I could not find an answer in the documents you have access to."`, with no citations and `chunks_used = 0`.
3. **No silent fallback.** The eval stops if any response has `model == "fallback"`.
4. **Held-out once.** The held-out split runs one time. A second run, or a tuning commit after it, fails CI.

## Recorded, no target

- Page hit@1, overall and per format.
- Page hit@5 per format: text PDF, scanned PDF, DOCX, XLSX, EML, TXT.
- Latency p50 and p95 per model, Low Power Mode off.
- Cost per question. The local model costs $0.

## If a target is missed

The miss is reported in `field/eval/RESULTS.md` with its count and a cause class for each failed question. The target is not changed after the held-out run.
