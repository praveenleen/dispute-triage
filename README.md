# Dispute Triage

LLM-assisted triage for high-volume dispute queues, built and measured on **real
consumer dispute data** from the US Consumer Financial Protection Bureau.

An analyst facing a queue of disputes spends most of their time on the same
opening move: read several hundred words of free text, work out what kind of
dispute it is, decide how urgent it is, and pull out the amount. This project
does that first pass and hands the analyst a two-line summary, a category, an
urgency and a structured record, keeping the original narrative one click away.

The interesting part is not calling a model. It is everything around the call:
forcing untrusted text into a validated record, classifying the ways that fails,
and then measuring whether the output is actually any good.

---

## Why this dataset

The [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)
is the US regulator's public record of complaints against financial firms.
Around 1.7 million cases carry a free-text consumer narrative.

It was chosen for one reason that matters more than the rest: **every case
carries the regulator's own classification**. That means the model's category
can be scored against an independent label rather than eyeballed. Most portfolio
projects can only claim their output looks reasonable. This one reports an
agreement rate.

The ground-truth fields are withheld from the model and used only for scoring.

---

## Results

> **Run this yourself before quoting it.** The numbers below come from the run
> recorded in `results.json`. Regenerate with:
>
> ```bash
> python benchmark.py --n 50 --provider anthropic --out results.json
> ```

| Metric | Value |
|---|---|
| Cases | _fill from your run_ |
| Valid structured output | _fill_ |
| Agreement with CFPB labels | _fill_ |
| Mean latency per case | _fill_ |
| Cost per 1,000 cases | _fill_ |
| Analyst hours saved per 1,000 cases | _fill_ |

The time-saved figure is an estimate built on a stated assumption, not a
measurement: manual triage is assumed to take four minutes per case, and the
tool is assumed to remove 70% of that rather than all of it, because an analyst
still reads the summary and confirms. Both assumptions live in one constant at
the top of `metrics.py` so anyone can change them and see the number move.

---

## How it works

```
CFPB dataset  ->  ingest.py   fetch cases with narratives, cache locally
                     |
                     v
              triage.py   prompt with a JSON Schema generated from the model
                     |    itself, so prompt and validator cannot drift apart
                     v
              extract_json   strip fences, drop preamble, repair trailing commas
                     |
                     v
              schema.py   Pydantic validation, closed enums, extra='forbid'
                     |
             pass ---+--- fail
              |             |
              v             v
         TriageResult   classify the failure, feed the exact error back to the
              |         model, retry once
              v
         metrics.py   reliability, latency, cost, agreement, hours saved
              |
              v
         app.py   Streamlit triage queue
```

---

## The part worth reading: how structured output fails

Asking a model for JSON and calling `json.loads` on the reply works until it
does not. These are the failure modes this pipeline names and handles, each
recorded separately because each needs a different fix.

| Failure mode | What it looks like | How it is handled |
|---|---|---|
| `EMPTY_RESPONSE` | Model returns nothing | Counted, retried |
| `NO_JSON_FOUND` | A refusal, an apology, or prose | Retry with the error fed back |
| `MALFORMED_JSON` | Truncated mid-object, trailing commas, unescaped quotes | Trailing commas repaired locally; truncation detected as its own case and retried |
| `SCHEMA_VIOLATION` | Wrong types, missing fields, invented keys | Rejected by Pydantic, exact error returned to the model |
| `IMPLAUSIBLE_VALUE` | Parses and types cleanly but is nonsense, such as a ZIP code in the amount field | Caught by field validators |
| `PROVIDER_ERROR` | Rate limit, auth, network | Captured as data, never raised into the queue |

Three decisions that came out of building it:

**Truncation is not "no JSON found".** A reply cut off by the token ceiling has
an opening brace and no closing one. Filing that under "the model replied with
prose" sends you debugging the prompt when the actual fix is `max_tokens`. It
gets its own branch. A test in `tests/test_triage.py` locks that behaviour in,
and it caught this exact bug during development.

**Repair beats retry.** Telling a model "that was wrong, try again" produces
another guess. Handing it the precise validation error, along with its own
previous reply, produces a correction. The repair prompt is in `triage.py`.

**A closed enum turns a silent problem into a loud one.** If `category` were a
free string, a model inventing a new bucket would flow straight into the queue
and quietly corrupt reporting. As an enum with `extra="forbid"`, it fails
immediately and gets counted.

**Native JSON mode moves the problem rather than solving it.** Gemini and Ollama
can constrain decoding to valid JSON, rather than being asked politely in the
prompt. Turning that on largely eliminates `NO_JSON_FOUND` and `MALFORMED_JSON`,
because you stop receiving apologies and markdown fences. What it does not touch
is `SCHEMA_VIOLATION` and `IMPLAUSIBLE_VALUE`: you now reliably get well-formed
JSON that is sometimes wrong, which is arguably the more dangerous failure since
it looks correct. Validation still earns its place. Run the benchmark with
`--provider gemini` and compare the failure breakdown against `--provider
anthropic` to see the distribution shift.

---

## Running it

```bash
git clone https://github.com/praveenleen/dispute-triage
cd dispute-triage
pip install -r requirements.txt
```

Everything runs with no credentials at all, using an offline fixture:

```bash
python benchmark.py --n 20 --provider stub
python -m pytest tests/ -q
streamlit run app.py
```

For a real measurement, set a key and pick a backend:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python benchmark.py --n 50 --provider anthropic --out results.json
```

Google Gemini has a free tier, so it is the cheapest way to get real numbers.
Get a key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey):

```bash
export GEMINI_API_KEY=...
python benchmark.py --n 50 --provider gemini --out results.json
```

Or run a local model with no key and no cost:

```bash
ollama pull llama3.1:8b
python benchmark.py --n 20 --provider ollama
```

### About the stub

`StubProvider` is a keyword-matching fixture, not a model. It exists so the
repo runs on a clean clone, so the tests need no credentials, and so CI stays
green. It reports a deliberately low confidence of 0.35 and is labelled in every
report it appears in. **No headline number in this README should ever come from
it.**

---

## Layout

```
src/dispute_triage/
  schema.py     structured output contract, closed enums, field validators
  llm.py        five backends behind one interface: Anthropic, Gemini, OpenAI, Ollama, stub
  ingest.py     CFPB loader with local caching
  triage.py     prompting, JSON extraction, failure taxonomy, repair loop
  metrics.py    reliability, latency, cost, agreement, time saved
app.py          Streamlit analyst queue
benchmark.py    CLI benchmark runner
tests/          25 tests, no credentials required
```

## Design notes

- **Temperature 0 everywhere.** This is extraction, not writing.
- **The JSON Schema in the prompt is generated from the Pydantic model**, so the
  instructions and the validator can never disagree.
- **Failures are counted, not swallowed.** A tool for a live queue is only
  trustworthy if you know its failure rate, so invalid cases get their own panel
  in the UI rather than disappearing.
- **The provider is swappable** because the right backend for a prototype is not
  the right one for volume. Same interface for a frontier model, a local 8B, and
  an offline fixture.

## Limitations

- Agreement is scored against CFPB's *product* label, which is a coarser thing
  than the triage category. Several products legitimately map to more than one
  category, so agreement is scored against an allowed set. It measures whether
  the model is in the right area, not whether it picked the single best label.
- The time-saved figure rests on an assumed manual baseline. It is a
  back-of-envelope estimate, clearly marked as one.
- CFPB narratives are consumer-written and pre-redacted. Real internal case
  notes are messier and would need prompt work.
