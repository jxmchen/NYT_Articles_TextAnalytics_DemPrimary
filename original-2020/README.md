# Democratic Primary 2020: Text Analysis of NYT Articles

A team project for a machine-learning course (2020), done with two classmates. We looked at how *The New York Times* covered Joe Biden and Bernie Sanders in the month before Super Tuesday (February 1 to March 2, 2020), and whether fundraising predicted which candidate won a state.

**Methods:** web scraping and the NYT Archive API, MongoDB, topic modeling (LSA and LDA), t-SNE, sentiment analysis (TextBlob), and logistic regression.

> **Note:** this is an archived class project. The data is not included (see [Data](#data)), so the notebooks can't be re-run as they are. Read the findings as exploratory; see [Limitations](#limitations).

## Questions

1. What topics does the NYT cover when it mentions each candidate?
2. Is the coverage more positive or negative for one candidate?
3. Can a state's fundraising numbers (number of donors and total amount) predict whether a candidate won it?

## What we found

### Topic modeling of headlines
- A word cloud of headlines shows "Sanders" as the most frequent name.
- Both topic models used eight topics. With LSA, "biden" appeared among the top 10 words of two topics and "sanders" in one. With LDA, "sanders, bernie" appeared in four topics and "biden" in two.
- The two methods disagree, so the headlines alone don't show a clear lean toward either candidate. We plotted both topic sets in 2D with t-SNE to compare them.

### Topic modeling of article text
- After stemming ("sanders" becomes "sander", "bernie" becomes "berni"), Sanders is still mentioned more than Biden, but the counts are much closer than in headlines.
- With 10 topics, Biden appears in 2 topics and Sanders in 5. One topic mentions Sanders, Biden, Buttigieg, Warren, Iowa and New Hampshire, and is most likely about the first two primary states.

### Sentiment
- We scored each article with TextBlob: **polarity** from -1 (negative) to +1 (positive), and **subjectivity** from 0 (objective) to 1 (subjective).
- We kept articles that mention one candidate more often than the other: 724 articles, 209 of which mention Biden more.
- Articles mentioning Biden more had a slightly lower average polarity. Average subjectivity was about the same for both groups, and below 0.5 (on the objective side).
- We did not test whether the polarity difference is statistically significant (see [Limitations](#limitations)).

### Fundraising and state wins
- For the 26 states with results at the time, we used two features per state: the number of unique donors and the total amount donated.
- We trained logistic regression models for Biden, for Sanders, and on the difference between the two. Test accuracies were 0.571, 0.778 and 0.667.
- With so few states, these numbers are not reliable (see below), so we can't conclude that fundraising predicts state wins.

## Limitations

- **Very small sample for the regression.** With 26 states and a 70/30 split, each test set has only 7 to 9 states: 0.571 means 4 of 7 correct. There is no baseline to compare against (for example, always predicting the more common outcome), and no cross-validation. The features were also not scaled.
- **The split wasn't reproducible.** The original code seeded Python's `random` module but drew the split from NumPy, so each run gave a different split. The seed is now fixed in the code, but the results above come from the original, unseeded runs.
- **Sentiment is a rough measure.** TextBlob scores words from a general-purpose word list, which is weak at reading tone in news writing. The difference in average polarity between the two groups is small and was not tested for significance.
- **"Mentions a candidate more" is a rough grouping.** An article can mention a candidate often for many reasons, so it's not a measure of the coverage being about that candidate.
- **One newspaper, one month.** The findings can't be generalized to media coverage as a whole.

## Corrections (2026)

These bugs were fixed in the code. The notebooks were **not** re-run, because the data isn't available:
- The train/test split now seeds NumPy, which it actually uses (it seeded the wrong random generator before).
- The scraper now sends its `User-Agent` header (it was being passed as a URL parameter by mistake).
- The sentiment charts' error bars are now each group's standard error computed from the data (they were hard-coded, and the two groups were swapped).

For privacy and copyright, outputs that showed individual donors' personal details and raw NYT article content were removed.

## Data

None of the data is included in this repo:
- **NYT articles:** metadata from the [NYT Archive API](https://developer.nytimes.com/docs/archive-product/1/overview) for February and March 2020, and article text from the NYT website. NYT content can't be redistributed.
- **Delegate results:** scraped from the NYT's 2020 primary results page.
- **Fundraising:** individual contributions to the Biden and Sanders campaigns, from the Federal Election Commission (FEC).

To run the collection notebooks, you need your own NYT API key (replace `YOUR_NYT_API_KEY`) and a local MongoDB server.

## Repo structure

| Notebook | What it does |
|---|---|
| `Data Collect and Prep/NYT Archive API.ipynb` | Gets article metadata from the NYT Archive API and downloads the articles |
| `Data Collect and Prep/NYT Article Text.ipynb` | Extracts article text and keeps articles that mention Biden or Sanders |
| `Data Collect and Prep/Delegate_Count_Scraping.ipynb` | Scrapes delegate counts for the Super Tuesday states |
| `Data Collect and Prep/data_dump_MongoDB.ipynb` | Loads articles, delegate counts and fundraising data into MongoDB |
| `ML and NLP/TopicModeling_headlines.ipynb` | Word cloud, LSA and LDA topic models of headlines, t-SNE plots |
| `ML and NLP/ML Text Analysis.ipynb` | Topic modeling and sentiment analysis of article text |
| `ML and NLP/Analysis with ML.ipynb` | Logistic regression on fundraising and delegates, plus LDA on abstracts |

Packages are listed in [`requirements.txt`](requirements.txt). The notebooks were written for Python 3.7.

## License

[MIT](../LICENSE)
