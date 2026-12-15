# How the NYT covered Biden and Sanders before Super Tuesday 2020

In the month before Super Tuesday (March 3, 2020), Bernie Sanders led the Democratic race and Joe Biden looked finished, until South Carolina. This project asks how *The New York Times* covered the two candidates in that month (how much, about what, and in what tone), and how that coverage lined up with the polls, the results and the money.

It is a 2026 rebuild of a 2020 class project, done the way I'd do it today: reproducible from one command, every measure checked against hand labels, and every comparison shown with its uncertainty. The original notebooks are kept in [`original-2020/`](original-2020/), and [what changed](#what-changed-since-2020) is listed below.

> **Status:** the polls, results and fundraising findings below are complete. The NYT coverage findings (attention, topics, tone) are built and tested but waiting for the article data and the hand-labeling; their sections say so.

## Findings

### 1. On Super Tuesday, the polls underestimated Biden in 13 of 14 states

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/polling-error-dark.png">
  <img alt="Dot plot of 18 contests comparing each contest's final polling average with the result, as Biden's margin over Sanders. In the four February contests the misses go both ways. In 13 of the 14 Super Tuesday states the result is to the right of the polls, toward Biden, by up to 23 points in Alabama." src="docs/figures/polling-error.png">
</picture>

In the four February contests the final polls missed in both directions (average −2.0 points, 95% interval −10.0 to +10.1). On Super Tuesday, three days after South Carolina, they missed in one direction: the result was better for Biden than the polls in 13 of 14 states, by **11.3 points** on average (95% interval 6.9 to 15.1). The size barely depends on how many days of polls are averaged: 10.7 points with 7 days, 11.7 with 21.

Part of this is mechanical: Pete Buttigieg and Amy Klobuchar dropped out on March 1 and 2 and endorsed Biden, after most of these polls were taken, and their voters were not in Biden's column yet. The rest is the speed of the shift after South Carolina. Either way, the polls in the race's final days described a race that no longer existed.

### 2. In February, Sanders led in the polls and in the money

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/poll-average-dark.png">
  <img alt="Line chart of the national polling average through February 2020. Biden starts near 30% and Sanders near 22%. They cross just after the New Hampshire primary; by late February Sanders is near 30% and Biden near 17%. Biden ticks up to 20% after South Carolina." src="docs/figures/poll-average.png">
</picture>

Biden entered February at about 30% nationally and Sanders at 22%. They crossed just after New Hampshire, and in late February Sanders led by about 13 points. After South Carolina Biden began to recover, but on March 2 he still trailed by 9.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/fundraising-dark.png">
  <img alt="Bar chart of individual contributions by month. January: Biden 9 million dollars, Sanders 25 million. February: Biden 18 million, Sanders 48 million. March: Biden 47 million, Sanders 33 million." src="docs/figures/fundraising.png">
</picture>

| Month | Biden | Sanders | Biden's share |
|---|--:|--:|--:|
| January 2020 | $8.9M | $25.1M | 26% |
| February 2020 | $18.1M | $47.6M | 28% |
| March 2020 | $46.6M | $32.8M | 59% |

Sanders raised more than twice as much as Biden in January and February. Biden out-raised him only in March, after South Carolina.

### 3. How the NYT covered the two candidates *(pending)*

These sections fill in once the NYT article data is fetched and the hand checks are done. The code, tests and charts for them are ready:

- **Attention:** articles naming each candidate per day, by phase of the race, with intervals.
- **Coverage vs polls:** did Biden's share of coverage move before or after his share in the polls? How did coverage change after each early contest?
- **Topics:** what each candidate's coverage was about, and which topics attached to whom.
- **Tone:** positive, neutral or negative toward each candidate, by phase; reported only if the model agrees well enough with hand labels (see the [codebook](docs/tone_codebook.md)).

Every number in the report, including the full tables behind each chart, is in [`docs/results.md`](docs/results.md), which the pipeline generates.

## Methods

### Finding mentions

The 2020 version counted the words "biden" and "sanders". That counted Hunter Biden and Sarah Huckabee Sanders, and missed "the former vice president". The new finder ([`prepare/mentions.py`](src/primary_coverage/prepare/mentions.py)) looks at each article's headline, abstract and lead paragraph for:

- the candidate's name forms ("Joseph R. Biden Jr.", "Mr. Biden", "Bernie Sanders") and descriptions used only for him in this race ("the former vice president", "the Vermont senator");
- but not other people with the same surname: known relatives and namesakes (Hunter and Jill Biden; Sarah Huckabee, Jane and Symone Sanders), "Mrs." or "Ms." before the surname, or, in prose, any name spaCy finds with another first name.

Accuracy is measured on 100 hand-checked article-candidate pairs. The sample is split by candidate and by the finder's answer, so its rare misses are found too; recall is weighted back to the real proportions.

### Attention and topics

**Attention** ([`analyze/attention.py`](src/primary_coverage/analyze/attention.py)) counts, per day and candidate, the articles that name him in the opening text, in the headline, and that the NYT tagged with him. Differences come with 95% intervals from a bootstrap that resamples whole days, because articles from the same day share the same news. Phases shorter than 5 days get no interval.

**Topics** ([`analyze/topics.py`](src/primary_coverage/analyze/topics.py)) replace 2020's LSA and LDA. Each article becomes a sentence embedding (all-mpnet-base-v2, pinned revision), BERTopic clusters them, and each cluster is described by its most distinctive words with the candidates' names removed, so topics describe what, not who. Five re-runs with other seeds measure stability. Topic names are drafted from keywords and reviewed by a person in [`labels/topic_names.csv`](labels/).

### Tone

The 2020 version scored whole articles with TextBlob, a general word list that measures an article's mood, not its tone toward a candidate. Now ([`analyze/tone.py`](src/primary_coverage/analyze/tone.py)):

- **The unit** is one sentence and one target candidate. "Mr. Sanders surged as Mr. Biden struggled" is judged twice: good news for one, bad for the other.
- **A written [codebook](docs/tone_codebook.md)** defines positive, neutral and negative, with rules for hard cases. Its reporting thresholds were fixed before any results.
- **Two local open-source models** label every sentence: DeBERTa-v3-large zero-shot and Qwen3-4B-Instruct. Both are pinned and cached.
- **About 200 hand-labeled sentences** pick the better model by Cohen's kappa. Below 0.40, tone isn't reported as a finding. 30 sentences are re-labeled a day later to measure the labeler's own consistency.

### Polls, results and money

[`analyze/outcomes.py`](src/primary_coverage/analyze/outcomes.py). The polling average uses polls from the previous 14 days, with each pollster counted once so daily trackers don't dominate. A contest's final polling average uses polls ending in the 21 days before it (7 and 14 shown too), and needs at least 2 pollsters. Intervals for the polling error resample contests.

The 2020 version trained a model on 26 states to predict winners from coverage. That can't work: NYT coverage is national, and the 14 Super Tuesday states voted on the same day, so coverage doesn't differ between them. This version is descriptive instead.

## Limitations

- **One month, one newspaper, opening text only.** The Archive API gives headlines, abstracts and lead paragraphs, not full articles.
- **Polling error isn't one cause.** Dropouts, endorsements, late deciders and thin state polling (2 pollsters in Alabama and Tennessee) all feed into it.
- **Caucus results are final-round votes.** In Iowa and Nevada, polls asked about first preferences.
- **Results come from Wikipedia** (pinned to one revision and spot-checked), because no single official dataset covers every contest.
- **Fundraising is by month,** so it can't show day-level timing.
- **Tone relies on one person's labels** (with a self-consistency check), and pronouns aren't resolved.

## Reproduce it

You need [uv](https://docs.astral.sh/uv/). The NYT data needs a free [NYT API key](https://developer.nytimes.com/); everything else is public.

```bash
uv sync                          # Python 3.13 and the exact package versions
cp .env.example .env             # then add your NYT API key to .env (git ignores it)
uv run pipeline fetch            # download and cache all data
uv run pipeline check            # data checks against known facts
uv run pipeline mentions         # find where each candidate is named or described
uv run pipeline attention        # coverage over time
uv run pipeline outcomes         # polls, results and money
uv run pipeline report           # charts and docs/results.md
uv run pytest                    # tests (offline, no keys needed)
```

Topics and tone use larger model packages (PyTorch, about 1 GB) and download about 10 GB of models on first use:

```bash
uv sync --group models
uv run pipeline topics           # then name the topics in labels/topic_names.csv
uv run pipeline tone --sheet     # 1. label 200 sentences by hand
uv run pipeline tone --recheck   # 2. label 30 again, a day later
uv run pipeline tone --compare   # 3. compare both models with your labels
uv run pipeline tone             # 4. score every sentence with the better model
```

Every download is cached with its checksum in `data/raw/`, so later runs are offline and give the same numbers. `data/` is never committed: NYT content can't be redistributed, so only aggregates are published.

## Data sources

| Data | Source | Notes |
|---|---|---|
| Articles, Feb 1 – Mar 2, 2020 | [NYT Archive API](https://developer.nytimes.com/docs/archive-product/1/overview) | Headline, abstract, lead paragraph and NYT's own tags. Not redistributed. |
| Results of every contest | Wikipedia, [*Results of the 2020 Democratic Party presidential primaries*](https://en.wikipedia.org/w/index.php?oldid=1388566610) | Pinned to one revision; spot-checked against official results. |
| Polls | FiveThirtyEight's 2020 primary polls (CC BY 4.0), via the [Internet Archive](https://web.archive.org/web/20230427025755/https://projects.fivethirtyeight.com/polls-page/data/president_primary_polls_historical.csv) | FiveThirtyEight closed in 2025; the archived file is pinned by checksum. |
| Fundraising | [OpenFEC API](https://api.open.fec.gov/developers/) | Campaign totals by month. No individual donors. |

## What changed since 2020

| | 2020 | Now |
|---|---|---|
| Articles | Scraped full text, stored in MongoDB | NYT Archive API only, cached locally with checksums |
| Mentions | Counting "biden" and "sanders" | Name forms and descriptions, namesakes excluded, hand-checked |
| Topics | LSA and LDA on word counts | Sentence embeddings and BERTopic, stability-checked, named by a person |
| Tone | TextBlob polarity of whole articles | Tone toward each candidate per sentence, two local models, validated against hand labels |
| Statistics | Means and charts | 95% intervals on every comparison, resampling days |
| Prediction | Logistic regression on 26 states | Dropped (see Methods); polls vs results instead |
| Engineering | 7 notebooks run by hand | A Python package with one command per stage, tests, type checks and CI |

## License

[MIT](LICENSE)
