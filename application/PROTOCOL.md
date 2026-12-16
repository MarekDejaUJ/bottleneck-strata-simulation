# Application: bounds on the probability of persuasion by an account of abortion care

Protocol, version 1. Written 29 November 2026, before any bound and any tabulation of an outcome by design arm was computed on the data. Scripts: `scripts/download.py` (files of the archive with checksums), `scripts/extract.R` (analysis file), `scripts/application.py` (bounds and tables). Package: `ibstrata` 0.6.0.

## 1. Data

Source: Testa, Schenk and Essel (2025), replication data for "The personal is political: Assessing the effects of personal narratives on public opinion", Harvard Dataverse, version 1.0, https://doi.org/10.7910/DVN/3BSS5C, license CC0 1.0; article: Schenk, Testa and Essel, American Politics Research 54(3), 279-291, https://doi.org/10.1177/1532673X251367376; preregistration of the survey experiment: https://doi.org/10.17605/OSF.IO/3MXHW. File used: `01_data/01_raw/abortion_raw.rda` of `apr_dataverse.zip`, 1,565 respondents of a quota sample of adult US citizens fielded by Qualtrics on 15 to 17 March 2023.

Design of the survey experiment, as stated in the preregistration and in the article. Every respondent receives three independent random assignments with equal probabilities: forced exposure or choice (1/2 each); for forced exposure, control, general argument or personal narrative (1/3 each); for choice, the offer of the general argument or of the personal narrative (1/2 each). A respondent of the control condition reads no account. A respondent of a forced account condition reads the account. A respondent of a choice condition is asked whether the respondent would like to read the account, reads the account after the answer Yes and proceeds without an account after the answer No. The two accounts state the same facts about one abortion at 22 weeks of pregnancy, the personal narrative in the first person and the general argument in the third person.

Known before the protocol was written: the design; the numbers of respondents in the five cells (forced control 251, forced general argument 268, forced personal narrative 260, choice with the general argument offered 414, choice with the personal narrative offered 372); the answers to the offers (general argument: 203 Yes, 211 No; personal narrative: 225 Yes, 146 No, 1 without answer); names, wordings, codes and missing counts of all columns; the distributions of the covariates in the five cells; the shares of Yes of the six outcome items over all respondents together (44.0% to 64.0%); and the published findings of the article, which concern average effects on indices of the outcome items. No outcome item was tabulated by design arm, by treatment or by choice.

## 2. Questions

- **A1 Persuasion.** What do the data say about the share of respondents whom an account moves from the answer No to the answer Yes on legal access to abortion, the PNS of the account for the answer Yes, and how far do the covariates narrow the bounds and shorten the interval?
- **A2 Backlash.** The same for the share of respondents whom the account moves from Yes to No, the PNS of the account for the answer No.
- **A3 Subgroups.** Do learned subgroups differ in the bounds of A1?
- **A4 Necessity and sufficiency.** What are the bounds on the probability that the account was necessary for the answer Yes among the respondents who chose the account and answered Yes (PN), and on the probability that the account would have produced the answer Yes among the respondents who declined the account and answered No (PS)?
- **A5 Design assumptions.** Do the data contradict the assumptions of the method?

## 3. Variables

Treatment x: the page with the account was displayed (all respondents of a forced account condition; respondents of a choice condition with the answer Yes). No treatment x': no account (forced control; respondents of a choice condition with the answer No).

Two analyses, each with three design arms from one randomized sample:

| Analysis | Forced x' arm | Forced x arm | Free-choice arm | Design probabilities |
|---|---|---|---|---|
| Personal narrative (primary) | forced control | forced personal narrative | choice, personal narrative offered | 2/7, 2/7, 3/7 |
| General argument | forced control | forced general argument | choice, general argument offered | 2/7, 2/7, 3/7 |

The forced control condition serves both analyses. The respondent without an answer to the offer of the personal narrative is left out.

Outcomes: the six items "By law, do you think women should have access to abortion if she ..." asked after the treatment stage, with the answers No and Yes as collected (`tc_legal_scale_post_1` to `_6`): (1) has already been pregnant for six weeks; (2) has already been pregnant for more than one trimester; (3) was not using birth control; (4) has a partner who disagrees with her decision; (5) has already had an abortion before; (6) wants an abortion for any reason. Primary outcome: item 6, the item without a condition on the circumstances. Every analysis is run for every item, and the tables report all items. A respondent without an answer to an item is left out of the analysis of the item.

Covariates, all asked before the treatment stage (26 columns): age in years (an entry above 1000 is read as a year of birth and replaced by 2023 minus the entry); woman; man; white; Black or African American; Hispanic or Latino; Asian; education (1 to 6); family income (1 to 12; the answer "Prefer not to say" set to missing) and an indicator of the answer "Prefer not to say"; ideology (1 to 7); party identification on seven points from strong Democrat to strong Republican, built from the four party questions; the six items on legal access asked before the treatment stage (0 No, 1 Yes); knowledge of the issue (1 to 5); importance of the issue (1 to 5); and six ratings of influences on the opinion (personal experience, friends and family, news media, social media, religion, politicians; 0 to 4). A missing value of a covariate is replaced by the median of the covariate over all 1,565 respondents. The open response, the rating "Other" with 807 missing answers and the three text columns are left out.

## 4. Estimators

All estimators are those of the simulation study (`studies/method-validation/PROTOCOL.md`, section on estimators with tuned first stages), with the same candidates and constants: two folds within the design arms; penalties 1, 10 and 100 of the logistic relevance model; 2, 3, 4 or 6 classes and penalties 1, 10 and 30 of the latent-class relevance model; choices by predictive fit and by the gain on one inner split of the fitting sample; bounds as sums over the design arms of mean scores adjusted by fitted means, with standard errors in closed form.

- **No covariates.** The Tian-Pearl bounds at the proportions of the three arms, with the whole-sample interval with a simultaneous critical value for the terms of a bound (95%).
- **person-classes** (primary): the terms of every respondent at the fitted distribution of the tuned latent-class relevance model, with the combined interval: the intersection of the two fold intervals at the level 0.9875 each and the whole-sample interval without covariates at the level 0.975.
- **clusters-tuned** and **person-logistic-tuned**: comparators, with the combined interval.
- **Subgroups (A3):** three classes of the latent-class relevance model with three classes and its tuned penalty, the terms of every respondent at the fitted mixture, intervals at the joint level 95% (`label_bounds`); the same for three k-means clusters of the fitted distributions of the tuned logistic relevance model with the terms of the cluster. The subgroups are described by the means of the covariates of their members.
- **PN and PS (A4):** without covariates and with the classes of person-classes as strata (`selected_term_bounds`, 200 bootstrap resamples per fold, intersection of the fold intervals).

Random numbers: the two folds come from the generator with the seed 0, the inner splits and the bootstrap resamples from the children of the seed sequence (20261129, analysis, item, direction, fold seed), the draws of the whole-sample interval from the children of the sequence (20261129, analysis, item, direction) extended by the entry 3, and k-means is seeded with the fold seed. The reported estimates are those of the fold seed 0. Sensitivity to the split: the estimators are repeated with the fold seeds 1 to 200, and the table reports the median and the 5th and 95th percentile of every limit over the 201 splits.

A2 exchanges the roles of the answers: the outcome y is the answer No.

## 5. Checks of the design assumptions (A5)

The method assumes that the design arm is independent of the covariates, the choice and the potential outcomes, and that the answer of a respondent after the account, or without the account, is the same under assignment and under choice. A respondent who declines an offer has read the offer, and a respondent of the control condition has read no offer, so the second assumption includes that the offer itself leaves the answer unchanged.

- Balance: standardized differences of the 26 covariates between the three arms of each analysis.
- Compatibility: under the assumptions, P(y after forced x) is at least P(x, y in the choice arm) and P(y' after forced x) is at least P(x, y' in the choice arm), and the same holds for x' with the forced control arm. For every item and both analyses the table reports the four differences with their standard errors and one-sided 95% upper confidence limits from the normal approximation; an upper limit below zero contradicts the assumptions.

## 6. Outputs

- `results/analysis-sets.csv`: respondents per arm, item and analysis.
- `results/bounds.csv`: one row per analysis, item, direction (persuasion, backlash) and estimator: estimates of the bounds, standard errors, intervals (intersection of the fold intervals, pooled, whole-sample, combined), chosen penalties and numbers of classes or clusters per fold.
- `results/splits.csv`: median and percentiles of the limits over the 201 splits.
- `results/subgroups.csv` and `results/subgroup-profiles.csv`: bounds and intervals per subgroup; covariate means per subgroup.
- `results/pn-ps.csv`: bounds and intervals for PN and PS.
- `results/balance.csv` and `results/compatibility.csv`: the checks of section 5.

## 7. Limitations, stated in advance

- Treatment means display of the page with the account; 8% to 16% of the pages were submitted within five seconds, and the survey holds no check of reading.
- The choice is a binary offer of one account. The bounds concern the population of the survey under an offer of the kind and carry no statement about choices among several accounts.
- The sample is a quota sample of an online panel, and the bounds describe the respondents of the sample.
- The published article of the data was known when the protocol was written. The estimators, the covariates, the outcomes and the constants are fixed here, and every item is reported.
- An effect of the offer on the answers of the respondents who decline would violate the assumptions of section 5; the compatibility check detects a violation only when the violation moves a margin beyond its bound.

## 8. Additional check, specified on 30 November 2026 after the results

- **A6 Two strata by the earlier answer.** How far do the bounds narrow with two strata formed by the answer to the same question before the treatment stage, without any fitted model, and what does the proposed estimator add beyond the two strata? Estimator `answer-strata`: for every analysis, item and direction, the stratifier assigns a respondent to one of two strata by the value of `legal_pre_<item>` (the covariate `legal_pre_k` for item k; a respondent with a missing earlier answer takes the median value, as in every estimator of the protocol), the terms of a stratum are selected from the respondents outside the fold with the shrinkage of the protocol, and the estimates, the intersection of the fold intervals and the combined interval follow section 4, with the folds of the fold seeds 0 to 200 and the whole-sample interval of the protocol. Script: `scripts/answer_strata.py`. Outputs: `results/answer-strata.csv` with the columns of `bounds.csv` for the fold seed 0 and the shares of the two strata, and `results/answer-strata-splits.csv` with the columns of `splits.csv` over the 201 fold seeds. The check was specified after the results of A1 to A5 were known and is reported apart from them.

## 9. Checks of the critical appraisal, specified on 7 December 2026

Script `scripts/review.py`; package `ibstrata` 0.7.0. The data, the analyses, the folds, the inner splits and the seeds are those of sections 4 and 8, so the rows of person-classes repeat the rows of `results/bounds.csv` and `results/splits.csv` (checked).

- **A7 Combined interval with a guarantee at point identification.** The fold intersection of person-classes intersected with the whole-sample interval at the level 0.9875 per side (critical values from the third child of the sequence (20261129, analysis, item, direction) extended by the entry 3), for every analysis, item and direction at the fold seed 0 and at the fold seeds 1 to 200 (median and 5th and 95th percentile of the limits).
- **A8 Bounds from the forced-treatment arms alone.** The Frechet bounds of the two forced-treatment arms without covariates, with the whole-sample interval at 0.95 per side, and person-classes with the terms of the forced-treatment arms at the same fitted models, with the combined interval of A7 built from the forced-arm whole-sample interval at 0.9875. The forced-arm bounds need neither the free-choice arm nor the assumptions on the offer and the mode of assignment. Fold seed 0, every analysis, item and direction.
- **A9 Imputation inside the training folds.** person-classes with a missing covariate of a respondent replaced by the median of the covariate among the respondents outside the fold of the respondent (the training sample of the fold map), in place of the median of all respondents. Fold seed 0, every analysis, item and direction, with the combined interval of A7.
- **Outputs.** `results/review-bounds.csv` (fold seed 0) and `results/review-splits.csv` (summary over the 201 fold seeds).

## 10. Version 5: the simple stratification as benchmark and the published estimator on the forced-treatment arms, specified on 15 December 2026

Scripts `scripts/design_check.py` (package `ibstrata` 0.11.0) and `scripts/design_dualbounds.py` (package `dualbounds` 2.0.0 in the environment of `../method-validation/comparator/requirements.txt`). The data, the analyses, the folds and the seeds are those of sections 4, 8 and 9. The checks were specified after the results of sections 1 to 9 were known, in answer to an editorial assessment that the simple stratification by the earlier answer is the benchmark of the application.

- **A10 The simple stratification with the calibration of A7.** The two strata of A6 by the earlier answer to the same question, with the Tian-Pearl terms and with the terms of the forced-treatment arms, the terms of a stratum selected out of fold as in A6, and the combined interval of A7: the intersection of the fold intervals at 0.9875 each with the whole-sample interval at 0.9875 per side (Tian-Pearl or forced terms, critical values from the third child of the sequence (20261129, analysis, item, direction) extended by the entry 3). Every analysis, item and direction, at the fold seed 0 and at the fold seeds 1 to 200 (median and 5th and 95th percentile of the limits). Outputs: `results/design-answer-strata.csv` (fold seed 0) and `results/design-answer-strata-splits.csv`.
- **A11 Dual bounds on the forced-treatment arms.** `DualBounds` of the package `dualbounds` on the respondents of the two forced-treatment arms of every analysis, item and direction (forced control against the forced account), with `f(y0, y1) = 1{y1 = 1, y0 = 0}` for the coded outcome of the direction, the 26 covariates with the median imputation of section 3, known propensities 1/2 (the two forced-treatment arms have the same allocation probability), `outcome_model = "ridge"` and `fit(nfolds = 5, aipw = True, alpha = 0.05)`; the global NumPy seed is set before every fit to the first 32-bit word of the seed sequence (20261129, analysis, item, direction) extended by the entry 9. Output: `results/design-dualbounds.csv` with the estimates, standard errors and interval of both ends.
