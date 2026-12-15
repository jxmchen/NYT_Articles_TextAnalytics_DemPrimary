# Tone codebook

This codebook defines what "tone toward a candidate" means in this project. The person labeling the check sample and both models follow the same rules.

## The unit

One **sentence** and one **target candidate** (Joe Biden or Bernie Sanders). A sentence that names both candidates is labeled twice, once for each.

Judge the sentence on its own. Don't use what you know about the article, the race or what happened next.

## The question

> **Does this sentence present the target candidate in a favorable or unfavorable light, or neither?**

Answer with one of three labels:

| Label | Use it when the sentence… | Examples (target in bold) |
|---|---|---|
| **positive** | reports success, strength, momentum, support or praise for the target, or describes him favorably | "**Mr. Biden** won South Carolina by nearly 30 points." · "Crowds of 15,000 turned out for **Mr. Sanders** in Texas." · "Representative Clyburn endorsed **Mr. Biden**." |
| **negative** | reports failure, weakness, decline, criticism, attacks, gaffes, scandal or doubts about the target, or describes him unfavorably | "**Mr. Biden** finished fifth in New Hampshire." · "Critics say **Mr. Sanders**'s plan would cost $30 trillion." · "Donors worried that **the former vice president** could not recover." |
| **neutral** | describes the target without a clear favorable or unfavorable slant: schedules, plans, quotes of his positions, procedural facts | "**Mr. Sanders** will campaign in Nevada on Friday." · "**Mr. Biden** has proposed expanding the Affordable Care Act." |

## Rules for hard cases

1. **Horse race counts.** Winning, leading, surging, raising money and drawing crowds are positive. Losing, trailing, slipping and running short of money are negative. The news is good or bad *for him*, even if the reporter takes no side.
2. **Criticism of him counts, even when attributed.** "Rivals called **Mr. Sanders** divisive" is negative for Sanders, because the reader learns something unfavorable about him.
3. **His attacks on others are about the others.** "**Mr. Biden** attacked Mr. Sanders's record on guns" is neutral for Biden, unless the sentence judges the attack ("a sharp, effective attack" is positive; "a clumsy attack" is negative). For Sanders, it is negative.
4. **His own claims about himself are neutral** unless the sentence backs them up or undercuts them. "**Mr. Biden** said he would win South Carolina" is neutral; "**Mr. Biden**, who had predicted victory, won South Carolina" is positive.
5. **Mixed sentences:** pick the side that dominates. If neither does ("**Mr. Sanders** won the popular vote but trailed in delegates"), use neutral.
6. **Not about him:** if the target is named only in passing (a list of candidates, "the Biden campaign's office address"), use neutral.
7. **Don't judge the policy.** Whether you like Medicare for All doesn't matter; only how the sentence presents the candidate does.

## Agreement thresholds (set before seeing any results)

The model's labels are compared with the hand labels using Cohen's kappa, which corrects for agreement expected by chance:

| Kappa | How the tone results are reported |
|---|---|
| 0.60 or more | Reported as findings. |
| 0.40 to 0.59 | Reported with a clear caution about measurement error. |
| below 0.40 | Not reported as findings: the README says tone couldn't be measured reliably. |

The better of the two models (by kappa on the hand labels) is used. The hand-labeled sample itself also gives a small, model-free estimate of each candidate's tone, shown alongside the model's.

## Known limits

- **One labeler.** There is no second person to measure human agreement. As a partial check, the labeler re-labels 30 sentences at least a day later, without looking at their first answers; that self-agreement is reported too.
- **Sentences, not articles.** A sentence can read differently in context; pronoun-only sentences ("He stumbled") aren't included, because the mention finder doesn't resolve pronouns.
