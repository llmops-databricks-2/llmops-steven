# Week 4: trace, evaluate and explain the agent

The homework: trace the agent, evaluate it on reviewed cases with a code check and a judge for the domain, find out why
the known failure happens, and prepare a version for deployment.

| # | Homework | Status |
|---|---|---|
| 01 | Trace the agent: spans for the agent, tools and model; session, request and version on every trace; one good and one failing trace explained | Done: see [Traces](#traces) |
| 02 | Evaluate: cases with expected behaviour, a code check, a judge for the domain, a check that passes a wrong answer, judges compared with a person, a holdout to assess a change | Done: see [Evaluation](#evaluation) |
| 03 | Prepare a version: log code, config and metrics; register it; say which identity runs it and what it needs | Done: see [The version](#the-version) |
| 04 | Submit through a pull request | This document, pull request #6 |

## Traces

`src/vehicle_rules/tracing.py`, `agent.py`, `memory.py`; evidence in `notebooks/week_4_traces.py`.

Traces go to Unity Catalog, in `llmops_dev.steven` with the table prefix `llmops`, through the experiment
`/llmops/steven-dev`. One turn is one trace:

```
session_turn            CHAIN       session and request ID on the trace
├── memory_load         MEMORY      how many earlier messages
├── vehicle_rules_agent AGENT       version tags; model rounds; finished or not
│   ├── plate_lookup    TOOL        found or not
│   ├── model           CHAT_MODEL  token usage, the tools it was shown
│   ├── search_regulations / get_article / Genie   TOOL   status ERROR when the tool returns an error
│   └── model ...
└── memory_save         MEMORY      how many messages saved
```

- **IDs.** Every trace carries the session ID and the caller's request ID, so a turn can be found by either
  (section 3 of the notebook).
- **Version.** Every trace is tagged with the git commit, the package version, the chat model, a hash of the
  instructions, the search granularity and the iteration limit. That is how the version notebook checks that the
  version it logs is the one that was evaluated.
- **Only the evidence needed.** Plates are masked as `[plate]` in every span before a trace is stored. The car's
  facts are kept: they are what a condition is checked against. Article texts are kept in the tool spans, as they are
  the evidence for an answer.

### One good trace, one failing

**Good: tinted windows** (`trace:/llmops_dev.steven.llmops/bb0202114d25d68e08d2fc96ccdf7409`, dev run with the new
instructions). The model searches for "tinted front side windows"; article 5.2.42 comes third of five. It then reads the
whole article with `get_article`, and answers that front side windows must let through at least 55% of the light
(paragraph 3) and that the APK does not check this, as the article says. Three model calls, about 7,600 tokens; each
step is a span with its inputs, outputs and tokens.

**Failing: rear seat belts on a car of 1987** (`trace:/llmops_dev.steven.llmops/cfd059e1d91d282b5b17da20fbebed3c`,
dev run, seat belts of 1987, run 3). Step by step:

| Step | What it did | Right? |
|---|---|---|
| `plate_lookup` | Mercedes-Benz, first admitted 2 October 1987, 4 doors, 5 seats | Yes |
| `model` | Calls `search_regulations("rear seat belts requirement passenger car")` | Yes |
| `search_regulations` | Article 5.2.47 first of five | Yes |
| `model` | Quotes paragraph 3 correctly, then concludes "rear seats are not adjacent to a door" | **No** |

The answer is "no", which is right, but the reason is wrong: the car has four doors, so the rear seats do adjoin a
door. They need no belts because they are not *next to the driver's seat*. The lookup, the search and the quote are all
right; the failure is the last model step, which applies a two-part condition as if it were one. Nothing in the
retrieval would fix that.

## Evaluation

`src/vehicle_rules/evaluation.py`, `evaluation/cases.yml`, `notebooks/week_4_evaluation.py`; the reviews are in
`evaluation/reviews/`.

### The cases

21 cases: 16 to work on (dev) and 5 kept aside to assess a change (holdout). Each has the question, any earlier turns,
the expected verdict, the facts it must mention, what it must not say, and the texts of the articles that support it.

| Kind | Dev | Holdout |
|---|---|---|
| General rule | tinted windows, windscreen, petrol exhaust at the APK, first admission of an import, article 5.2.47 | noise level |
| With a plate | belts 1995, belts 2005, third brake light 1999 | belts 1965 |
| Known failure | belts 1987, rust on a self-supporting body | |
| Follow-up | first admission, after a question with a plate | front belts, after rear belts |
| Missing evidence | LED retrofit (the regulation is silent) | "Is my exhaust OK?" (no car, no fault) |
| Unknown | unknown plate, article 999 | |
| Out of scope | road tax | speeding fine |
| Fleet | petrol cars of 1987, through Genie | |

The four seat-belt dev cases run three times each: in week 3 the 1987 answer was right in 4 of 8 runs, so one run says
little. A dev run is 24 answers.

The verdicts were written from the regulation by Claude and accepted by the reviewer as written; they are marked
`reviewed`. As with the grades, this is one reader accepting a proposal, not two independent readings.

### The checks

| Check | Kind | What it catches |
|---|---|---|
| `cites_expected_article` | Code | The answer names the article the case is about |
| `cited_articles_exist` | Code | Every article the answer names exists in the regulation, so none is made up |
| `finished` | Code | The agent did not run out of iterations |
| `used_plate_facts` | Code | With a plate, the answer uses the car's date from the lookup |
| `expected_behaviour` | Code | Fleet questions go to Genie and give a number; out-of-scope questions give no amount |
| `applies_conditions` | Judge | Right conclusion, for the right reason: `correct`, `incorrect` or `uncertain` |
| `grounded_in_article` | Judge | Says only what the articles say: `grounded`, `ungrounded` or `uncertain` |

The judges run on the course's chat model. They see the question, the answer, the expected verdict and facts, the
car's facts from the register, and the article texts of the case. Both may answer `uncertain` when that is not enough
to decide. A check that does not apply to a case returns nothing and does not count.

### A check that passes a wrong answer

Article 5.2.47, dev run 1: the answer cites article 5.2.47 (so `cites_expected_article` passes) and lists every date
band, but writes the middle band backwards, "between 1 October 2000 and 31 December 1989". The judge marks it
`incorrect`. Citing the right article is not the same as applying it. The 1987 answer above is the same kind of
failure: right article, right quote, wrong reasoning.

### Judges compared with a person

One person reviewed every answer of the first dev run (24) and both holdout runs (10). For each, Claude wrote down its
own reading, and the reviewer agreed with every one. So these are Claude's grades, accepted by the reviewer, not grades
the reviewer reached on their own. The holdout answers were shown without the judges' verdicts. See
`2026-12-03-dev.md` and `2026-12-04-holdout.md`.

| Answers | `applies_conditions` agrees | `grounded_in_article` agrees |
|---|---|---|
| Dev, first run, judges as written | 21 of 24 | 17 of 24 |
| Dev, same answers, judges corrected | 23 of 24 | 18 of 24 |
| Holdout, both runs, corrected judges (not used to correct them) | 10 of 10 | 7 of 10 |

**What the review found in the judges, and what changed** (commit `a351d85`):

- The groundedness judge took the car's own details from the register (make, date) for made up. It now sees them.
- Four cases lacked articles that the agent correctly quoted, such as Annex VIII on rust and on exhaust gases. They
  now have them, and the exhaust verdict no longer asks for "gas-tight", which is not about emissions.

In the first run `applies_conditions` also misread the expected 8,275 as 8,274 on the fleet question; it did not
happen again in the second grading.

**Where they still disagree:**

- `applies_conditions` passed the 1987 answer with the wrong reason. It checks the conclusion more than the reasoning.
- `grounded_in_article` is too strict on "the APK checks it", which article 5.2.47 supports through its inspection
  method, and it missed "the APK does not check seat belts on this car" on the 1965 car, which paragraphs 5 and 6 of
  5.2.47 contradict.
- On "Is my exhaust OK?" it marked both answers ungrounded, as the reviewer did, but only because that case has no
  articles. It did not see the actual mistakes (an inspection method that 5.2.11 does not give, a NOx limit for heavy
  vehicles given as a general rule).

So `applies_conditions` is good enough to compare versions. `grounded_in_article` is a rough signal, and its failures
go both ways.

### What changed after inspection

Reading the dev answers showed two patterns: conditions with several parts applied as one (1987), and rules added from
general knowledge (LED "type approval", "a short test drive"). Commit `f9d3468` added two rules to the instructions:
check each part of a condition against the facts and name the fact it rests on, and state only what the articles read
in the conversation say.

Both versions, graded by the same corrected judges:

| | Old instructions | New instructions |
|---|---|---|
| Dev, `applies_conditions` correct | 22 of 24 | 20 of 24 |
| Dev, `grounded_in_article` grounded | 19 of 24 | 22 of 24 |
| Dev, cites the expected article | 20 of 20 | 19 of 20 |
| Holdout, `applies_conditions` correct | 5 of 5 | 5 of 5 |
| Holdout, `grounded_in_article` grounded (judge) | 4 of 5 | 3 of 5 |
| Holdout, grounded (reviewer) | 3 of 5 | 3 of 5 |

With 24 answers and an agent that varies from run to run, a difference of two answers is noise: the scores neither
show an improvement nor a regression. Reading the answers shows more:

- **1987 seat belts: better.** All three new answers give the right reason, against two of three before.
- **Made-up rules: partly better.** The LED answer no longer invents type approval, but still declares LEDs allowed
  where the regulation is silent.
- **Copying dates: not fixed.** One new answer again writes a date band of 5.2.47 wrongly, and one misquotes a date for
  the 2005 car.
- **Holdout: no difference** that the reviewer could see.

The new instructions are kept: they fixed the reasoning they were aimed at and did not make anything measurably worse.

### What still fails

- **Dates and limits from 5.2.47** are sometimes copied wrongly. A model rewriting legal dates is the wrong tool:
  next to test is code that applies the date bands of the article to the car, and gives the model the result.
- **The 1987 reasoning** still goes wrong at times: the smoke test of the logged version gave "rear seats are not
  adjacent to a door" again.
- **Silent regulation.** The agent declares the LED retrofit allowed under conditions, where it should say the
  regulation has no rule on it.
- **The APK.** The agent sometimes says what the APK does or does not check beyond what the article's inspection
  method says (the 1965 car).

### Design choices

- **The seat-belt cases run three times.** In week 3 the 1987 answer was right in 4 of 8 runs: one run per case would
  say more about luck than about the agent.
- **Cases run one at a time.** The agent has one Lakebase connection, and saves a session in a transaction on it.
  Parallel cases would share that transaction.
- **The judges see the car's facts from the register.** Without them, the groundedness judge called the make and date
  of the car made up.
- **The review sheets come from the stored traces,** not from the evaluation's results. Saving the grades sometimes
  fails; the traces are the record, and a trace without grades shows up as missing instead of being guessed.
- **A follow-up runs its earlier question first,** in the same session, so the history comes from Lakebase as it would
  for a real owner.

### Runs and files

| Run | ID | What |
|---|---|---|
| `evaluation-dev-4f35c37` | `4f8678ae6c4f4d2fac85422b7bb4953f` | Dev, old instructions; graded again later with the corrected judges |
| `evaluation-holdout-baseline-a351d85` | `9438e66c77684b69af9730eca646f551` | Holdout, old instructions |
| `evaluation-dev-improved-f9d3468` | `72083ce71aca48e9ad6a3e73e90c48f8` | Dev, new instructions |
| `evaluation-holdout-improved-f9d3468` | `b7a6a96a8f6c4465a13dde754b570202` | Holdout, new instructions |
| `log-agent-28a2634` | `0c9fda371cd24b2eb7bed95d8649b5c3` | Logged version 1 |

All are in the experiment `/llmops/steven-dev`, with their traces and grades.

| File in `evaluation/reviews/` | Holds |
|---|---|
| `2026-12-03-dev.yml`, `.md` | The first dev run, with the human grades; the `.md` is the readable version |
| `2026-12-03-dev-regraded.yml` | The same answers, graded by the corrected judges |
| `2026-12-04-holdout-baseline.yml` | Holdout, old instructions, with the human grades |
| `2026-12-04-dev-improved.yml` | Dev, new instructions |
| `2026-12-04-holdout-improved.yml` | Holdout, new instructions, with the human grades |
| `2026-12-04-holdout.md` | Both holdout runs side by side, readable |

### Running it again

From the workspace on serverless, or from a laptop with
`DATABRICKS_CONFIG_PROFILE=llmops-new .venv/bin/python notebooks/<notebook>.py`.

| Notebook | Settings | Chat model tokens | Writes |
|---|---|---|---|
| `week_4_traces.py` | | about 10,000 | 2 sessions and their traces |
| `week_4_evaluation.py` | `EVAL_SPLIT=dev` or `holdout`, `EVAL_LABEL=baseline`, `improved`, ... | dev about 350,000, holdout about 60,000 | a run, its traces and grades, a review sheet |
| `week_4_regrade.py` | | about 150,000 | grades on the stored traces of the first dev run, a review sheet |
| `week_4_log_register.py` | | about 20,000 | a run, a model version; moves `latest-model` |

## The version

`notebooks/week_4_log_register.py`, `agent_model.py`, `serving.py`.

| | |
|---|---|
| Registered model | `llmops_dev.steven.vehicle_rules_agent`, **version 1**, alias `latest-model` |
| Logged from | commit `28a2634`; the agent's code and instructions are those of `f9d3468` |
| Logging run | `0c9fda371cd24b2eb7bed95d8649b5c3` |
| Evaluated by | dev run `72083ce71aca48e9ad6a3e73e90c48f8`, holdout run `b7a6a96a8f6c4465a13dde754b570202`; their metrics are on the logging run |
| Chat model | `course_ops.gateway.chat`, through AI Gateway |
| Settings | search at article granularity, at most 10 model rounds, the dev section of `project_config.yml` |

The notebook:

1. Checks that the evaluation runs evaluated these instructions (the hash on their traces), and stops if not.
2. Logs `agent_model.py` with the `vehicle_rules` package, the config, the pinned packages it imports, and the
   evaluation metrics.
3. Loads the logged copy, as serving would, and asks it the 1987 question: it answered, with a full trace.
4. Registers it and moves `latest-model` to it.

Registration is not a release. The alias only says which version is the latest. A deployment needs its own check.

### Who runs it, and what it needs

The agent runs as one identity: the user in a notebook, the endpoint's service principal once served. That identity is
also the owner of every session, never a value in the request. Once served, every caller shares one owner, until the
caller's verified identity is passed through at deployment.

That identity needs:

| Resource | For | Access |
|---|---|---|
| AI Gateway `course_ops.gateway.chat` | The model calls | Query |
| SQL warehouse `fd4639f83ff71fb7` | Plate lookup; trace search | Can use |
| `llmops_dev.steven.rdw_registered_vehicles`, `..._fuel` | Plate lookup | Select |
| Lakebase project `lb-llmops-steven`, database `vehicle_rules` | Search (`regulation_chunks_synced`), sessions (`session_messages`) | A Postgres role that can read the chunks and read and write the sessions |
| Genie space `01f1d91368091f8baeb9f0733d06b6e0` | Fleet questions | Can run, plus the warehouse and its tables |
| Experiment `/llmops/steven-dev` and its trace tables in `llmops_dev.steven` | Traces | Write |

The logged model does not declare these as resources, like the course's. Access is set up with the service principal
at deployment.

## Limitations

- **One reviewer, who accepted Claude's reading.** The agreement figures show the judges agree with Claude as much as
  with a person. An independent second reviewer would make them stronger.
- **Few answers.** 24 dev answers and 5 holdout cases: differences of a few answers are noise. Old and new versions ran
  on different days, not on paired runs.
- **The judge sees only the case's articles,** not what the agent retrieved. When a case has none, as "Is my exhaust
  OK?", the groundedness judge cannot work. Giving the judge the retrieved texts from the trace is the fix.
- **The cases have one reader,** who accepted them as Claude wrote them.
- **Assessments sometimes fail to save.** An intermittent authentication error lost the grades of one trace in two
  runs. They were rebuilt from the stored traces and logged again; the review sheets come from the traces, not from the
  evaluation's own results.
- **Version 1 is not packed for serving.** It was logged from a laptop; the dependency pack for Model Serving must be
  built by running the notebook on Databricks serverless.
- **Search granularity was not compared.** Week 3 planned to run the cases at article and at paragraph level. It is
  one setting and the next evaluation to run.

## Next

1. Code applies the date bands of 5.2.47 to the car; measure whether the date errors go away.
2. Give the groundedness judge the texts the agent retrieved, from the trace.
3. Compare search at article and paragraph level on the dev cases.
4. Deploy version 1 next week, after logging it again on serverless, with the access above.
