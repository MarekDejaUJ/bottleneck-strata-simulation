# Bottleneck Strata Simulation

The repository `bottleneck-strata-simulation` contains the data and code for the simulation study and application in Marek Deja, *Bounding probabilities of causation by stratifying on treatment choice* (manuscript). Release 5.0.2 covers 29 simulation questions in 11 experiments and 11 application questions and checks.

## Simulation questions

The simulation protocol (`PROTOCOL.md`) fixed Q1 to Q17 before their respective runs. Version 4 fixed Q14 to Q17 on November 29, 2026, after the results of Q1 to Q13 were known. The questions concern the probability of necessity and sufficiency (PNS), the probability of necessity (PN) and the probability of sufficiency (PS).

1. Validity (Q1) is the share of replicates in which the population bounds of a stratifier contain the true PNS, PN and PS.
2. Population widths (Q2) show how much each component of a stratifier contributes to tighter PNS bounds.
3. Finite-sample behavior (Q3) covers endpoint errors, interval length and coverage at the true PNS and at both ends of the identified set.
4. Two information bounds (Q4) relate the width lost through stratification to conditional mutual information and the largest possible loss.
5. Two latent profiles on separate groups of covariates (Q5) allow a comparison of the two-group bottleneck, single stratifiers and product strata.
6. Latent profiles with effects of both signs (Q6) test how the results for width and coverage change when the sign varies across profiles.
7. Estimators without strata (Q7) select terms per unit or average fitted bounds for comparison with strata built on the same first-stage model.
8. Graded heterogeneity and interactions (Q8) extend the comparison to continuous covariates and response types that depend on products of covariates.
9. Clustering rules (Q9) include the bottleneck and k-means on the same fitted distributions under rare outcomes and unequal arm sizes.
10. The study compares width, interval length and coverage for fixed numbers of strata (Q10) and a number chosen inside the fitting fold.
11. Interval sensitivity (Q11) measures changes in coverage and length of the fold intersection as the constants of the estimator vary.
12. The study compares the exact rule based on pairs of terms (Q12) with the bottleneck and k-means as estimation error falls.
13. Design arms with probabilities that depend on covariates (Q13) allow a comparison of stratified bounds with and without weights.
14. First-stage tuning (Q14) compares interval length, population width and coverage with logistic and latent class models tuned inside the fitting fold. The protocol named `person-classes` with the combined interval as the primary estimator before the run.
15. The study compares the family of selection rules chosen inside the fitting fold (Q15) with each family separately.
16. Joint intervals for three learned subgroups (Q16) measure simultaneous coverage of the true PNS and of the ends of the full-covariate bounds.
17. The number of folds (Q17) varies between two and five for comparisons of length and coverage of the fold intersection and the pooled interval.

On November 30, 2026, section 7 specified Q18 and Q19 after the results of Q1 to Q17 were known.

18. The study varies the constants of the proposed estimator (Q18) to measure changes in interval length, population width and coverage across fits, tuning grids and inner splits.
19. The single-split check (Q19) compares length and coverage for one fold interval and the intersection of two fold intervals, each with and without the whole-sample interval.

On December 7, 2026, section 8 specified Q20 to Q26 after the results of Q1 to Q19 were known.

20. The combined interval check (Q20) compares length and coverage at whole-sample levels of 0.975 and 0.9875 per side to allow for point identification.
21. Experiment 10 examines point and near-point identification (Q21) by measuring interval length and coverage at identified set widths of 0, 0.02 and 0.06.
22. Restricting selection to the forced-treatment arms (Q22) isolates the effect of terms involving choice on width, interval length and coverage at the same three-arm fit. The check also reproduces the Q14 estimates and fold intervals.
23. For subgroups from a single split (Q23), one fold supplies the labels and the other supplies the estimates for assessing interval length and simultaneous coverage.
24. Selection without loss (Q24) measures how often the selected pair matches the width of a binding pair and how often the selected terms match the first binding terms.
25. Experiment 9 compares the Horvitz-Thompson and Hájek forms of weighted arm means (Q25) and the coverage of the resulting intervals.
26. The Q14 replicates give coverage of both ends of the identified set together and of three interior points (Q26), with Monte Carlo standard errors.

On December 15, 2026, section 9 (protocol version 5) fixed Q27 to Q29 after the results of Q1 to Q26 were known and before the run of Q27 to Q29. An amendment before the run specified the seeds for the inner splits of the two-arm estimator.

27. The gain from terms involving choice (Q27) measures how far the free-choice arm narrows the population Fréchet bounds with and without covariates and at each end with the full covariates.
28. The primary comparison (Q28) measures mean combined interval length for three arms against two arms at the same sample size. Q28 also measures coverage and compares all terms with forced terms alone at the same three-arm fit.
29. The study compares dual bounds (Q29) from `dualbounds` on the two-arm sample and on the forced-treatment arms of the three-arm sample with the Q28 estimators at matched calibration.

## Application questions

The application in `application/` uses the public survey experiment on accounts of abortion care by Testa, Schenk and Essel (2025, [Harvard Dataverse](https://doi.org/10.7910/DVN/3BSS5C), [article](https://doi.org/10.1177/1532673X251367376)). The survey randomly assigned 1,565 adult US citizens in a quota sample to forced exposure or choice.

On November 29, 2026, the application protocol (`application/PROTOCOL.md`) fixed A1 to A5, the variables, the estimators and the random numbers before the first calculation of bounds or tabulation of outcomes by design arm.

1. Persuasion (A1) concerns the share of respondents whom an account moves from No to Yes on legal access to abortion.
2. Backlash (A2) concerns the share whom an account moves from Yes to No.
3. Subgroup comparisons (A3) measure differences in the bounds on persuasion across learned subgroups.
4. Necessity and sufficiency (A4) concern PN among respondents who chose the account and answered Yes, and PS among respondents who declined the account and answered No.
5. Design checks (A5) assess covariate balance across arms and compatibility of the observed probabilities with the design assumptions.

On November 30, 2026, section 8 specified A6 after the results of A1 to A5 were known.

6. The earlier answer (A6) to the same question defines two strata for comparison with the proposed estimator.

On December 7, 2026, section 9 specified A7 to A9 after the results of A1 to A5 were known. The checks reuse the data, folds and seeds of A1 to A6 and reproduce the original rows for `person-classes` in `bounds.csv` and `splits.csv`.

7. The combined interval (A7) for `person-classes` uses the Q20 calibration at fold seed 0 and over 201 splits.
8. The forced-treatment arms (A8) supply the Fréchet bounds without covariates and the forced terms for selection at the same three-arm fit.
9. Imputation within folds (A9) uses medians from each training sample to replace missing covariates in the analysis with the A7 interval.

On December 15, 2026, section 10 specified A10 and A11 after the results of A1 to A9 were known.

10. The two strata by earlier answer (A10) use the A7 calibration with all Tian-Pearl terms and with forced terms alone, at fold seed 0 and over 201 splits.
11. Dual bounds (A11) from `dualbounds` give estimates, standard errors and an interval for respondents assigned to forced control or the forced account.

## Versions

- Release 5.0.2 (current release). The summary of the coverage reference of Q11 takes every interval over the same estimators, those with all four intervals; in release 5.0.1 each interval took the estimators with that interval, so the plug-in rows included the estimator that averages fitted bounds. The table `q11-coverage-reference.csv` and `scripts/summarize.py` change, and every other protocol, script and table equals release 5.0.1.
- Release 5.0.1 (https://doi.org/10.5281/zenodo.25282951). Release 5.0.1 gives the README and the archive metadata the title of the manuscript. The protocols, scripts, result tables and ibstrata 0.11.0 equal those of release 5.0.0.
- Release 5.0.0 (https://doi.org/10.5281/zenodo.25276932). Protocol version 5 adds Experiment 11 and the design comparisons in Q27 to Q29. Experiments 1 to 5 and 11 pair each three-arm design with a two-arm design of the same size. The published package `dualbounds` 2.0.0 computes the dual bounds of Ji, Lei and Spector (2023) on the two-arm sample and on the forced-treatment arms of the three-arm sample. Release 5.0.0 also includes the checks Q20 to Q26 and A7 to A11, ibstrata 0.11.0 and the specification of the separate comparator environment in `comparator/requirements.txt`.
- Release 4.1.0. Section 7 of `PROTOCOL.md` and section 8 of `application/PROTOCOL.md` added the checks on the constants of the proposed estimator (Q18), a single split (Q19) and two strata by the earlier answer (A6) on November 30, 2026. Release 4.1.0 added the scripts and tables for the checks and retained every table and script of 4.0.0.
- Release 4.0.0 first published the results of protocol versions 3 and 4. Protocol version 3 added Q7 to Q13 and Experiments 4 to 9. The 120,000 rows for the estimators retained from release 2.0.0 repeat the earlier results exactly. Protocol version 4 retained the rows of version 3 and added Q14 to Q17 on the data sets of Experiments 1 to 5 and 7. The additions covered first-stage tuning, selection of a family of rules, subgroup intervals and comparisons of two and five folds. Release 4.0.0 also introduced the application, with a protocol, three scripts, the analysis file and eight tables. The archive included ibstrata 0.6.1.
- Release 2.0.0 (https://doi.org/10.5281/zenodo.24360369) included protocol version 2 and the results of the run with ibstrata 0.2.0. Experiments 1 and 2 keep the simulated populations, the seeds and the stratifiers of version 1.0.0, and the rows of the kept stratifiers repeat the rows of version 1.0.0. Release 2.0.0 added six stratifiers (the bottleneck with a logistic first-stage model, the bottleneck without relevance weights, k-means on weighted covariates, k-means on fitted distributions, strata of pairs of terms, quantile groups of the fitted effect), the estimate with binding terms selected out of fold and its interval, the coverage of the intervals at the ends of the identified set, population bounds on PN and PS, the narrowest bounds of two, three and four strata, the exact population bounds of the true latent profiles in the replicate tables, 100 further replicates per cell of Experiment 2, and Experiment 3.
- Release 1.0.0 (https://doi.org/10.5281/zenodo.24350575) included protocol version 1 and the results of the run with ibstrata 0.1.0.

## Files

| Path | Content |
|---|---|
| `PROTOCOL.md` | Simulation protocol, version 5, including the checks in sections 7 and 8 and the design comparisons in section 9 |
| `scripts/simulation.py` | Experiments 1 to 3: simulated data, stratifiers, estimators without strata, estimated and population bounds, intervals; writes `exp1-replicates.csv` to `exp3-replicates.csv` |
| `scripts/simulation_more.py` | Experiments 4 to 9; writes `exp4-replicates.csv` to `exp9-replicates.csv` |
| `scripts/simulation_added.py` | Estimators of questions Q14 to Q17 on the data sets of Experiments 1 to 5 and 7; writes `exp1-added-replicates.csv` to `exp5-added-replicates.csv` and `exp7-added-replicates.csv` |
| `scripts/summarize.py` | Cell tables and tables of questions Q1 to Q13 |
| `scripts/summarize_added.py` | Cell tables and tables of questions Q14 to Q17 |
| `scripts/simulation_checks.py`, `scripts/summarize_checks.py` | Replicates and tables for Q18 and Q19 |
| `scripts/simulation_review.py`, `scripts/summarize_review.py` | Replicates for Q20 to Q25, including Experiment 10, and tables for Q20 to Q26 |
| `scripts/simulation_design.py` | Experiment 11 and the two-arm samples of Experiments 1 to 5 and 11 for Q27 and Q28 |
| `scripts/design_dualbounds.py` | Dual bounds on both samples for Q29 |
| `scripts/summarize_design.py` | Replicate tables and summaries for Q27 to Q29 |
| `scripts/compare_rows.py` | Comparison of the replicate tables of two runs |
| `comparator/requirements.txt` | Package versions for the separate environment of both `design_dualbounds.py` scripts |
| `results/tables/` | 73 simulation result tables, with tables larger than 90 MiB stored as `.csv.gz` |
| `application/PROTOCOL.md` | Application protocol of November 29, 2026 (A1 to A5), with checks A6 to A11 in sections 8 to 10 |
| `application/scripts/download.py` | Download of the replication archive of the source data from Harvard Dataverse, with checksums |
| `application/scripts/extract.R` | Analysis file from the raw file of the replication archive |
| `application/scripts/application.py` | Bounds, intervals, subgroups and checks of the design assumptions for A1 to A5 |
| `application/scripts/answer_strata.py` | Two strata by the earlier answer for A6 |
| `application/scripts/review.py` | Combined intervals, forced terms and imputation within training folds for A7 to A9 |
| `application/scripts/design_check.py` | Two strata by the earlier answer with the A7 calibration for A10 |
| `application/scripts/design_dualbounds.py` | Dual bounds on the forced-treatment arms for A11 |
| `application/data/analysis.csv` | Analysis file of the application: 1,565 respondents and 37 columns, without panel identifiers and without text answers |
| `application/results/` | 15 application result tables |
| `ibstrata-0.11.0/` | ibstrata 0.11.0, the Python package for the method, with tests and documentation |
| `LICENSE` | GNU General Public License, version 3 (scripts) |
| `LICENSE-DATA` | Creative Commons Attribution 4.0 International (protocols, README and tables) |

## Terms

The protocols, scripts and tables retain the names used in the earlier questions. The manuscript uses the following terms.

| Earlier name | Manuscript term |
|---|---|
| person | unit (a respondent in the application) |
| regime | latent profile |
| access regime, practice regime (Experiment 2) | information reach profile, information practice profile |
| relevance model | first-stage model |
| selection map, fold map | selection rule, selection rule fitted for a fold |
| forced arm | forced-treatment arm |
| `person-classes` | proposed estimator with a tuned latent class model |
| recalibrated combined interval (Q20) | combined interval in the manuscript |

The **augmented outcome** consists of the design arm, treatment and outcome. In the two **forced-treatment arms**, assignment determines treatment (x or x'). In the **free-choice arm**, the unit chooses treatment. The observed cell records the outcome in a forced-treatment arm and the treatment and outcome together in the free-choice arm.

A **first-stage model** estimates the distribution of the augmented outcome given the covariates. The study uses nearest neighbors, multinomial logistic regression within each arm, gradient-boosted trees and latent class models. A **selection rule** assigns one lower and one upper term of the PNS bounds to each covariate value. The proposed estimator selects the pair binding at each unit's fitted distribution from a latent class model fitted outside the unit's fold.

The **forced terms** give the Fréchet bounds from the two forced-treatment arms. The Tian-Pearl bounds add two **terms involving choice** at each end. The lower bound takes the largest lower term and the upper bound takes the smallest upper term. Q22 and A8 restrict selection to the forced terms while keeping the three-arm fit. The **two-arm estimator** in Q28 fits and tunes the latent class model on a separate sample of the same size from the same population, with equal allocation to the two forced-treatment arms.

The **combined interval** intersects the fold intervals with the whole-sample interval without covariates. The manuscript uses 0.9875 for each of two folds and for each side of the whole-sample interval (Q20 and A7). The earlier combined interval in Q14 and A1 uses 0.975 per side of the whole-sample interval. Under the coverage conditions for both parts, the higher level gives asymptotic coverage of at least 95% for the true PNS even at point identification.

The **dual bounds** of Ji, Lei and Spector (2023) in Q29 and A11 use `dualbounds` 2.0.0 with five folds, known treatment probabilities of 1/2 and the default ridge outcome model. The interval extends 1.96 standard errors beyond each endpoint estimate. Q29 also reports pooled estimates of the proposed and two-arm estimators at the same calibration. The earlier label `unit-terms` denotes selection per unit with a logistic first-stage model in the design with a free-choice arm.

### Estimators of Q1 to Q13

| Estimator | Stratifier or estimate | Experiments |
|---|---|---|
| `plain` | no strata | 1 to 5, 7 |
| `oracle` | the true latent profiles | 1 to 3 |
| `random` | strata drawn at random | 1, 3 |
| `bottleneck` | the information bottleneck with the nearest-neighbor first-stage model | 1 to 3 |
| `bottleneck` | the information bottleneck with the logistic first-stage model, the stratifier with the label `bottleneck-logistic` in Experiments 1 to 3 | 6, 8 |
| `bottleneck-unweighted` | the bottleneck with the nearest-neighbor first-stage model without relevance weights in the smoother | 1 (three latent profiles and purity above 0), 3 |
| `bottleneck-logistic` | the information bottleneck with the logistic first-stage model | 1 to 3, 7 |
| `bottleneck-k2`, `bottleneck-k3`, `bottleneck-k4`, `bottleneck-k5`, `bottleneck-k6`, `bottleneck-k8` | the information bottleneck with the logistic first-stage model and 2, 3, 4, 5, 6 and 8 strata | 1 (three latent profiles and decoy structure; 2, 4, 5 and 6 strata), 3 (2, 3, 5 and 6 strata), 4 (2, 3, 4, 6 and 8 strata), 5 (4 strata) |
| `bottleneck-auto`, `bottleneck-auto1` | the information bottleneck with the logistic first-stage model and the number of strata chosen inside the fitting fold: one stratum when the largest gain in width is at most c standard errors, otherwise the smallest number among 2, 3, 4 and 5 (2, 3, 4 and 6 in Experiment 4) with a gain within one standard error of the largest gain; c = 0 for `bottleneck-auto` and c = 1 for `bottleneck-auto1` | 1 to 4 |
| `bottleneck-boost-k4` | the information bottleneck on the fitted distributions of the first-stage model with gradient-boosted trees, four strata | 4, 5 |
| `bottleneck-boost-auto`, `bottleneck-boost-auto1` | the rule for the number of strata of `bottleneck-auto` and `bottleneck-auto1` (numbers 2, 3, 4 and 6) with the first-stage model with gradient-boosted trees | 5 |
| `bottleneck-neighbors-k4` | the information bottleneck with the nearest-neighbor first-stage model and four strata, for n up to 1500 | 4, 5 |
| `kmeans` | outcome-blind k-means on all covariates | 1 to 3 |
| `kmeans` | k-means with the squared Euclidean distance on the fitted distributions of the logistic first-stage model, the stratifier with the label `kmeans-fitted` in Experiments 1 to 3 | 6, 8 |
| `kmeans-weighted` | k-means on the covariates scaled by the square roots of the relevance weights | 1 to 3 |
| `kmeans-fitted` | k-means with the squared Euclidean distance on the fitted distributions of the logistic first-stage model | 1 to 3 |
| `kmeans-k4` | k-means with the squared Euclidean distance on the fitted distributions of the logistic first-stage model, four strata | 4 |
| `kmeans-arm` | k-means on the fitted distributions of the logistic first-stage model with every design arm normalized to one | 6 |
| `kmeans-root` | k-means on the square roots of the fitted distributions of the logistic first-stage model | 6 |
| `kmeans-terms` | k-means on the values of the four lower and the four upper terms of the PNS bounds at the fitted distributions of the logistic first-stage model | 8 |
| `term-pairs` | strata of pairs of a lower and an upper term of the PNS bounds, chosen and assigned at the fitted distributions of the logistic first-stage model | 1 to 3, 8 |
| `term-pairs-soft` | the pairs of `term-pairs` with memberships proportional to exp(-60 * (width of the pair - smallest width)) at the fitted distribution of the person | 1 to 3 |
| `term-pairs-soft20`, `term-pairs-soft60`, `term-pairs-soft200` | the pairs of `term-pairs` with the memberships of `term-pairs-soft` and the constant 20, 60 and 200 in the place of 60 | 8 |
| `effect-quantiles` | quantile groups of the fitted effect of the logistic first-stage model | 1 to 3 |
| `reach-practice` | the two-group specification of the multivariate bottleneck, with two information reach strata and two information practice strata | 2 |
| `kmeans-groups`, `bottleneck-groups` | product strata of two clusterings with two strata each, one on the fitted distributions of a logistic first-stage model of the information reach covariates and one on the fitted distributions of a logistic first-stage model of the information practice covariates, by k-means and by the bottleneck | 2 |
| `unit-terms` | estimate without strata: bounds with the lower and the upper term selected per person at the fitted distribution of the logistic first-stage model (the dual bounds of Ji, Lei and Spector, 2023, for the design with a free-choice arm) | 1 to 5, 8 |
| `unit-terms-boost` | the estimate of `unit-terms` with the first-stage model with gradient-boosted trees | 4, 5 |
| `fitted-average` | estimate without strata: the average over the persons of the bounds at the fitted distributions of the logistic first-stage model | 1 to 5, 8 |
| `fitted-average-boost` | the estimate of `fitted-average` with the first-stage model with gradient-boosted trees | 4, 5 |
| `plain, weighted`, `plain, unweighted` | no strata, with the persons weighted by the inverse of the probability of their design arm given the covariates, and without weights | 9 |
| `bottleneck-logistic, weighted`, `bottleneck-logistic, unweighted` | the information bottleneck with the logistic first-stage model and three strata, with the weights of `plain, weighted`, and without weights | 9 |

Among the estimators of Q1 to Q13, the estimators without strata are `unit-terms`, `unit-terms-boost`, `fitted-average` and `fitted-average-boost`; every other label of the table names a stratifier. The information bottleneck with the logistic first-stage model and the information bottleneck with gradient-boosted trees cluster the fitted distributions of the first-stage model; in Experiments 4, 5, 6, 8 and 9 the annealing runs on a random subset of at most 1,500 fitted distributions of the fitting sample. The four labels of Experiment 9 contain a comma and stand in quotation marks in the CSV files.

### Estimators of Q14 to Q17

The estimators of Q14 to Q17 fit one selection rule per fold on the units outside the fold (the fitting sample or fitting fold). A rule selects one pair of terms for all units, one pair per stratum or the binding pair at each unit's fitted distribution. The bounds sum the arm means of the selected scores after adjustment by the fitted score means. The standard errors have a closed form. The common pair and the pairs for strata use proportions from the fitting sample. The proportions of a stratum shrink toward the pooled proportions with the weight of 20 units per design arm.

The latent class model gives every person a class by a multinomial logistic regression on the standardized covariates, with the penalty of half the penalty constant times the squared norm of the coefficients. Every class has one distribution of the observed cell within every design arm, estimated with one pseudo-observation at the pooled proportions of the arm, and all design arms enter one likelihood. The fitted distribution of a person is the mixture of the class distributions with the class probabilities of the person. The model is fitted by expectation-maximization from the k-means clusters of the fitted distributions of the logistic first-stage model with the chosen penalty, with at most 60 iterations and a stop when the largest change of a class probability of a person falls below 0.001.

The choices of an estimator are made inside the fitting sample of every fold, on one inner split of the fitting sample into two halves within the design arms. Every candidate is fitted on the first half and judged on the second half, and the chosen candidates are fitted again on the whole fitting sample. The choices use two criteria and one rule:

- Predictive fit of a first-stage model: the mean log probability of the observed cell of a person given the design arm and the covariates, among the persons of the second half. The predictive fit chooses the penalty of the logistic first-stage model among 1, 10 and 100, the penalty constant of the latent class model among 1, 10 and 30 for each of 2, 3, 4 and 6 classes, and the number of classes of `person-classes` among the four models with chosen penalty constants. Among equal values the smallest candidate is taken.
- Gain of a selection rule: the mean paired difference, among the persons of the second half and as a sum over the design arms, between the width of one pair of terms selected on the first half and the width of the terms of the rule, with the standard error of the difference.
- Rule on the gains for a number of strata or classes among 2, 3, 4 and 6: the number one, with one pair of terms for all persons, when no gain is positive, and otherwise the smallest number with a gain within one standard error of the largest gain. The rule is the rule of `bottleneck-auto` with the threshold 0.

| Estimator | Selection rule of a fold | Experiments |
|---|---|---|
| `one-stratum` | one pair of terms for all persons | 1 to 5, 7 |
| `clusters` | k-means clusters (squared Euclidean distance, best of 10 starts) of the fitted distributions of the logistic first-stage model with the penalty 1, with the number of clusters from the rule on the gains and one pair of terms per cluster; one pair of terms for all persons when the rule returns one | 1 to 5 |
| `clusters-tuned` | the rule of `clusters` on the logistic first-stage model with the penalty chosen by the predictive fit | 1 to 5, 7 |
| `boost-clusters` | the rule of `clusters` on the first-stage model with gradient-boosted trees | 1 to 5 |
| `person-logistic-tuned` | the terms of every person at the fitted distribution of the logistic first-stage model with the chosen penalty | 1 to 5 |
| `person-classes` | primary estimator of the study: the terms of every person at the fitted distribution of the latent class model with the number of classes of the largest predictive fit | 1 to 5, 7 |
| `person-classes-guard` | the rule of `person-classes` in a fold with a positive gain of the rule, and one pair of terms for all persons in every other fold | 1 to 5 |
| `person-classes-rule` | the terms of every person at the fitted distribution of the latent class model with the number of classes from the rule on the gains; one pair of terms for all persons when the rule returns one | 1 to 5 |
| `classes-strata` | the classes of the model of `person-classes` as strata, every person in the class with the largest class probability, with one pair of terms per class | 1 to 5 |
| `choice` | the family with the largest gain at the number from the rule, among the rules of `clusters-tuned`, `boost-clusters` and `person-classes-rule`, the first family among equal gains; one pair of terms for all persons when no gain is positive | 1 to 5 |
| `choice-fit` | the choice of `choice` with the rule of `person-classes` in the place of the rule of `person-classes-rule` | 1 to 5 |
| `labels-clusters` | bounds per subgroup: three k-means clusters of the fitted distributions of the logistic first-stage model with the chosen penalty as subgroups, with one pair of terms per cluster | 1 to 5 |
| `labels-classes` | bounds per subgroup: the three classes of the latent class model with three classes and its chosen penalty constant as subgroups, every person in the class with the largest class probability, with one pair of terms per class | 1 to 5 |
| `labels-classes-person` | bounds per subgroup: the subgroups of `labels-classes` with the terms of every person at the fitted distribution of the same model | 1 to 5 |
| `clusters-tuned-f5`, `person-classes-f5` | `clusters-tuned` and `person-classes` with five folds within the design arms and all choices repeated inside every fitting sample of four folds | 1 (three latent profiles, decoy structure, purity 0 and 0.85), 4 (n of 600 and 1500) |

Every estimator of the table other than the two estimators with five folds has two folds, the folds of the estimators of Q1 to Q13 in the same replicate. The estimators of the application carry the same labels and definitions. The application adds the label `no-covariates`: the Tian-Pearl bounds at the proportions of the whole sample in `bounds.csv`, and the bounds on PN and PS with one stratum in `pn-ps.csv`.

## Design

Experiments 1 to 9 have 89 cells. The replicate tables of Q1 to Q13 hold 266,600 rows, one per cell, replicate and estimator, and the replicate tables of Q14 to Q17 hold 210,000 rows on the data sets of 73 of the cells; no row holds an error message. Experiments 7 and 10 have 1,000 replicates per cell. Each other experiment has 200. The common setting is a binary treatment and a binary outcome with x = 1 and y = 1 of interest, three design arms with the probability 1/3 each, and learned stratifiers fitted with two-fold cross-fitting within the design arms. Every replicate draws its data from a seed fixed by the cell and the replicate number (master seed 20261117), so a rerun with the same software on the same platform gives the same row.

Experiment 1 crosses purity (0, 0.6, 0.85), decoy structure (absent, present), sample size n (300, 600, 900, 1500) and the number k of latent profiles (2, 3): 48 cells with 200 replicates each and 156,800 rows in `exp1-replicates.csv`. Fifteen estimators run in every cell; `bottleneck-unweighted` runs in the 16 cells with three latent profiles and purity above 0, and `bottleneck-k2`, `bottleneck-k4`, `bottleneck-k5` and `bottleneck-k6` run in the 12 cells with three latent profiles and decoy structure.

Experiment 2 has a binary information reach profile and a binary information practice profile carried by separate groups of covariates, purity 0.85, decoy structure absent or present and n of 600, 900 or 1500: 6 cells with 200 replicates each, k = 4 strata, 17 estimators and 20,400 rows in `exp2-replicates.csv`.

Experiment 3 has four latent profiles with effects of both signs and without tied terms of the bounds, prototypes of the profiles drawn anew in every replicate, decoy structure absent or present and n of 600 or 1500: 4 cells with 200 replicates each, k = 4 strata, 20 estimators and 16,000 rows in `exp3-replicates.csv`.

Experiment 4 (graded heterogeneity) has ten normal covariates without latent profiles. The probabilities of the response types change smoothly with three linear indices of the covariates, the coefficients are drawn anew for every replicate, and one population per replicate serves all sample sizes. The factor is n (600, 1500, 3000, 6000): 4 cells with 200 replicates each and 11,600 rows in `exp4-replicates.csv`, from 14 estimators in every cell and `bottleneck-neighbors-k4` at n of 600 and 1500.

Experiment 5 (interactions) takes the population of Experiment 4 with other indices: the sign of the product of the first and the second covariate, the sign of the product of the third and the fourth covariate, and half of the fifth covariate. The factor is n (600, 1500, 3000): 3 cells with 200 replicates each and 5,800 rows in `exp5-replicates.csv`, from 9 estimators in every cell and `bottleneck-neighbors-k4` at n of 600 and 1500.

Experiment 6 (clustering rules) has three latent profiles with prototypes drawn anew for every replicate. The factors are the population (rare outcomes, balanced), the allocation of the forced x' arm, the forced x arm and the free-choice arm ((1/3, 1/3, 1/3), (0.2, 0.2, 0.6), (0.4, 0.4, 0.2)) and n (1500, 4000): 12 cells with 200 replicates each, four clustering rules with three strata and 9,600 rows in `exp6-replicates.csv`. One population per replicate serves all allocations and sample sizes.

Experiment 7 (tied terms) has the eight cells of Experiment 1 without decoy structure in which the covariates leave the bounds unchanged and n is 300 or 1500: purity 0 with two and with three latent profiles, and two latent profiles at purity 0.6 and 0.85. Every cell has 1,000 replicates and the estimators `plain` and `bottleneck-logistic`: 16,000 rows in `exp7-replicates.csv`. The replicates 0 to 199 use the data sets of Experiment 1, with other bootstrap resamples for the intervals for PN and PS and for the intervals of the sensitivity settings.

Experiment 8 (error of the fitted distributions) has two populations without decoy structure, with prototypes drawn anew for every replicate: three latent profiles with the compositions of Experiment 1 at purity 0.85 (three strata) and the four latent profiles of Experiment 3 (four strata). The factor is the number of persons the first-stage model is fitted on (250, 500, 1000, 2000, 4000, 8000, 16000, 32000), as nested subsets of one fitting sample per replicate: 2 cells with 200 replicates each, and 8 subsets with 9 estimators give 28,800 rows in `exp8-replicates.csv`. The rows of Experiment 8 hold population quantities only: every rule is fitted on the subset and evaluated on the evaluation sample.

Experiment 9 (design arms that depend on covariates) has three latent profiles with the compositions of Experiment 1 at purity 0.85, without decoy structure, with prototypes drawn anew for every replicate and with probabilities of the design arms that depend on the first three covariates. The factor is n (1500, 3000): 2 cells with 200 replicates each and 1,600 rows in `exp9-replicates.csv`, from two stratifiers, each with weights and without weights.

Experiment 10 (Q21) has three latent profiles and a true PNS of 0.30. The share of always units equals the width of the identified set (0, 0.02 or 0.06). Sample sizes are 600 and 1,500.

Experiment 11 (Q27 to Q29) varies treatment choice by response type within three latent profiles. Selection on gains (`gamma` = 0 or 2) shifts the logit of choosing x up for helped units and down for hurt units. Selection on levels (`lam` = 0, 1, 2 or 4) shifts the logit up for always units and down for never units. Sample sizes of 600, 1,500 and 3,000 complete the 24 cells.

In Experiments 1 to 5 and 11, each replicate adds a two-arm sample of the same size as the three-arm sample. The seed sequence for the two-arm sample extends the replicate key by 6. The inner splits use the two children of the key extended by 10, and the whole-sample critical values use the key extended by 7.

The estimators of Q14 to Q17 run on the data sets of Experiments 1 to 5 and 7: a replicate keeps the sample, the evaluation sample and the two folds of its rows of Q1 to Q13, and the random numbers of the estimators come from the children of the seed sequence of the replicate extended by the entry 4. In each of the 65 cells of Experiments 1 to 5 a replicate has 14 rows, the eleven estimators with two folds from `one-stratum` to `choice-fit` and the three estimators of the bounds per subgroup. Ten cells add the two estimators with five folds: the eight cells of Experiment 1 with three latent profiles, decoy structure and purity 0 or 0.85, and the two cells of Experiment 4 with n of 600 and 1500. In each of the eight cells of Experiment 7 a replicate has three rows: `one-stratum`, `clusters-tuned` and `person-classes`. The replicate tables of Q14 to Q17 hold 137,600 rows for Experiment 1, 16,800 for Experiment 2, 11,200 for Experiment 3, 12,000 for Experiment 4, 8,400 for Experiment 5 and 24,000 for Experiment 7.

## Tables

The folder `results/tables/` holds 73 simulation tables. The file names starting with `exp` identify replicate and cell tables for Q1 to Q17. The prefixes `checks`, `review` and `design` identify the later replicate tables. Each question summary carries the question number in the file name. The archive compresses tables larger than 90 MiB, including `exp1-replicates.csv.gz` and `exp1-added-replicates.csv.gz`. `pandas.read_csv` reads compressed tables directly.

Population quantities come from the evaluation sample of a replicate: 20,000 covariate vectors drawn from the population of the replicate, with the exact distribution of the augmented outcome at every covariate vector. Widths, errors and coverage concern the PNS for x = 1, y = 1 unless a column names PN or PS. For the Tian-Pearl PNS bounds, the lower bound is the largest of four lower terms and the upper bound is the smallest of four upper terms. The binding terms of a distribution attain the two bounds, the binding pattern is the pair of the binding lower and the binding upper term, and the margin is the gap in width between the narrowest and the second narrowest pair of a lower and an upper term. The identified set is the interval of the population bounds of the full covariates for the terms in use (Tian-Pearl or Fréchet). For `oracle` the ends of the identified set are the exact bounds of the true latent profiles. An interval with a lower limit above the upper limit is an empty intersection, counted with the width 0 and as an interval that contains no value. A column is empty in the rows of the estimators without the quantity of the column.

### Prefixes of estimates and intervals

A prefix in a column name marks an estimate and the 95% interval of the estimate. The estimate with binding terms selected out of fold takes, for every fold and every stratum, the lower and the upper term that bind among the persons outside the fold, with the margins of the stratum shrunk toward the pooled margins by the weight of 20 persons per design arm; the two terms are evaluated among the persons of the fold, strata with fewer than 2 persons of a design arm in the fold are merged, and the bounds of the two folds are averaged. A fold interval is the Imbens-Manski interval of one fold, and the intersection of the two fold intervals, each at the level 0.975, has the level 0.95 by the union bound. The first table of prefixes describes the tables of Q1 to Q13, and the column Experiments lists the experiments whose cell tables `exp1-cells.csv` to `exp9-cells.csv` hold columns with the prefix.

| Prefix | Estimate and 95% interval | Experiments |
|---|---|---|
| `plug` | plug-in estimate of the stratified bounds with its Imbens-Manski interval; for `fitted-average` and `fitted-average-boost`, the average of the bounds at the fitted distributions with its Imbens-Manski interval | 1 to 5, 7 |
| `sel` | estimate with binding terms selected out of fold with the intersection of its fold intervals; for `unit-terms` and `unit-terms-boost`, the bounds with terms selected per person with the intersection of their fold intervals; in Experiment 9, the estimate of the prefix `arm`, with weights or without weights | 1 to 7, 9 |
| `selavg` | Imbens-Manski interval built on the estimate `sel` and its standard errors, with the folds treated as independent | 1 to 5, 7 |
| `selnorm` | intersection of the fold intervals built from one-sided normal bounds at the level 0.9875 per bound; for `unit-terms` and `unit-terms-boost`, the interval from one-sided normal bounds at the level 0.975 per bound on the estimate `sel` | 1 to 5, 7 |
| `sim` | whole-sample interval without strata, with a simultaneous critical value for the terms of a bound; one interval per replicate, repeated in the rows of all estimators | 1 to 5, 7 |
| `comb` | combined interval: the intersection of the fold intervals of `sel`, each at the level 0.9875, with the whole-sample interval without strata at the level 0.975 | 1 to 5, 7 |
| `cand` | rows of `unit-terms` and `unit-terms-boost`: interval from the selection among two candidates, no covariates and terms per person, with one critical value per side at the level 0.975 | 1 to 5 |
| `cand3` | rows of `unit-terms` and `unit-terms-boost`: interval from the selection among three candidates, no covariates, terms per person and strata (`bottleneck-logistic` in Experiments 1 to 3; `bottleneck-k4` for `unit-terms` and `bottleneck-boost-k4` for `unit-terms-boost` in Experiments 4 and 5) | 1 to 5 |
| `raw` | rows of `unit-terms` and `unit-terms-boost`: the bounds with terms selected per person without the adjustment by fitted means, with the intersection of their fold intervals | 1 to 5 |
| `arm` | rows of `plain` and `bottleneck-logistic`: estimate with binding terms selected out of fold as sums over the design arms of mean scores, with standard errors in closed form and without merging of strata, with the intersection of its fold intervals | 1 to 3, 7 |
| `armavg` | rows of `plain` and `bottleneck-logistic`: Imbens-Manski interval built on the estimate `arm` and its standard errors | 1 to 3, 7 |
| `shrink0`, `shrink5`, `shrink50` | rows of `plain` and `bottleneck-logistic`: the estimate `sel` and the intersection of its fold intervals with the shrinkage weight of 0, 5 and 50 persons per design arm in the place of 20 persons | 1, 7 |
| `minarm5`, `minarm10` | rows of `plain` and `bottleneck-logistic`: the estimate `sel` and the intersection of its fold intervals with the merging threshold of 5 and 10 persons of a design arm in a fold in the place of 2 persons | 1, 7 |
| `sel_pn`, `sel_ps` | rows of `plain` and `bottleneck-logistic`: the estimate with binding terms selected out of fold and the intersection of its fold intervals for PN and for PS | 1 to 3, 7 |

The second table of prefixes describes the estimators of Q14 to Q17 in the tables of Q14 to Q17, with F the number of folds of the estimator, 2 or 5. The estimators of Q1 to Q13 in the tables of Q14 to Q17, the rows with the source `reference`, keep the definitions of the first table.

| Prefix | Estimate and 95% interval |
|---|---|
| `sel` | the bounds of the selection rules of the folds, with the intersection of the fold intervals: the Imbens-Manski intervals of the F folds, each at the level 1 - 0.05 / F, with the level 0.95 by the union bound |
| `selavg` | pooled interval: the Imbens-Manski interval built on the bounds `sel` and their standard errors, which treat the folds as independent |
| `comb` | earlier combined interval for Q14 to Q17, the intersection of the fold intervals at 1 - 0.025 / F each with the whole-sample interval at 0.975 per side (see Q20 for point identification) |
| `combavg` | the pooled interval at the level 0.975 intersected with the whole-sample interval without strata at the level 0.975; the protocol states no guarantee for the interval |
| `sim` | whole-sample interval without strata, with a simultaneous critical value for the terms of a bound; one interval per replicate, repeated in the rows of all estimators |

### exp1-replicates.csv, exp2-replicates.csv, exp3-replicates.csv, exp4-replicates.csv, exp5-replicates.csv and exp7-replicates.csv

One row per cell, replicate and estimator. A description that names experiments limits the column to the tables of the named experiments; every other column occurs in all six tables. The plug-in columns stand without a prefix (`pns_lower`, `ci_lower`), `sel_avg_ci` holds the interval `selavg` and `arm_avg_ci` holds the interval `armavg`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and empty in Experiments 4 and 5 |
| replicate | replicate number, from 0 |
| true_pns, true_pn, true_ps | true PNS, PN and PS of the simulated population |
| full_lower, full_upper | population PNS bounds stratified by the full covariates, averaged over the evaluation sample |
| full_pn_lower, full_pn_upper, full_ps_lower, full_ps_upper | population bounds on PN and PS stratified by the full covariates |
| oracle_lower, oracle_upper | exact population PNS bounds stratified by the true latent profiles; empty in Experiments 4 and 5 |
| binding_patterns | number of pairs of binding lower and upper term of the PNS bounds that hold at least 1% of the evaluation sample |
| best_width_2, best_width_3, best_width_4, best_width_6 | narrowest population width of the PNS bounds of two, three, four and six strata: the minimum over the sets of as many pairs of terms of the mean, over the evaluation sample, of the smallest width of a chosen pair; `best_width_6` in Experiments 4 and 5 |
| margin_below_02, margin_below_05 | share of the evaluation sample with a margin below 0.02 and below 0.05 |
| estimator | estimator label |
| error | message of a failed fit; empty otherwise |
| pns_lower, pns_upper, pn_lower, pn_upper, ps_lower, ps_upper | plug-in estimates of the bounds on PNS, PN and PS; in the rows of `fitted-average` and `fitted-average-boost`, `pns_lower` and `pns_upper` hold the averages over the persons of the bounds at the fitted distributions |
| se_lower, se_upper | bootstrap standard errors of the plug-in PNS endpoints (200 resamples within the design arms, memberships held fixed); in the rows of `fitted-average` and `fitted-average-boost`, the standard errors of the two averages |
| ci_lower, ci_upper | Imbens-Manski 95% interval for the PNS built on `pns_lower`, `pns_upper` and their standard errors |
| strata | number of strata of the plug-in estimate after merging strata with an expected size below five persons |
| incompatible | number of strata whose estimated margins violate P(Y_x = y) ≥ P(X = x, Y = y) for some value x of the treatment and y of the outcome |
| sel_lower, sel_upper | PNS bounds with binding terms selected out of fold, averaged over the two folds; in the rows of `unit-terms` and `unit-terms-boost`, the bounds with terms selected per person: sums over the design arms of the mean scores of the selected terms, adjusted by the fitted means of the scores |
| sel_se_lower, sel_se_upper | standard errors of `sel_lower` and `sel_upper` with the folds treated as independent, from the bootstrap standard errors of the fold endpoints (200 resamples within folds and design arms, memberships and selected terms held fixed); in the rows of `unit-terms` and `unit-terms-boost`, standard errors in closed form |
| sel_ci_lower, sel_ci_upper | 95% interval of the estimate with selected terms: the intersection of the Imbens-Manski intervals of the two folds, each at the level 0.975; a lower limit above the upper limit marks an empty intersection |
| sel_avg_ci_lower, sel_avg_ci_upper | secondary interval: Imbens-Manski 95% interval built on `sel_lower`, `sel_upper` and their standard errors |
| sel_strata | largest number of strata of a fold after merging strata with fewer than two persons of a design arm |
| pop_lower, pop_upper | population PNS bounds of the stratifier on the evaluation sample; for `oracle`, the exact bounds of the true latent profiles; for `unit-terms` and `unit-terms-boost`, the population value of the bounds with terms selected per person, the mean over the evaluation sample of the selected terms at the exact distributions; for `fitted-average` and `fitted-average-boost`, the population value of the average of fitted bounds, the mean over the evaluation sample of the bounds at the fitted distributions |
| pop_pn_lower, pop_pn_upper, pop_ps_lower, pop_ps_upper | population bounds of the stratifier on PN and PS |
| info_c_v_given_t | conditional mutual information I(C; V \| T) between the covariates and the augmented outcome given the strata, in nats, on the evaluation sample; empty for `oracle` and for the estimators without strata |
| information_bound | kappa * sqrt(I(C; V \| T) / 2) with kappa = 6, the bound of the paper's theorem on the width lost by compression; empty for `oracle` and for the estimators without strata |
| loss | width lost relative to the full covariates, (full_lower - pop_lower) + (pop_upper - full_upper); empty for `oracle` |
| sel975_ci_lower, sel975_ci_upper | intersection of the Imbens-Manski intervals of the two folds, each at the level 0.9875 |
| selnorm_ci_lower, selnorm_ci_upper | intersection of the fold intervals built from one-sided normal bounds at the level 0.9875 per bound; in the rows of `unit-terms` and `unit-terms-boost`, the interval from one-sided normal bounds at the level 0.975 per bound on `sel_lower` and `sel_upper` |
| info_b_v_given_t | conditional mutual information I(B; V \| T) between the binding pattern and the augmented outcome given the strata, in nats, on the evaluation sample; empty for `oracle` and for the estimators without strata |
| pattern_bound | kappa * sqrt(I(B; V \| T) / 2) with kappa = 6, the bound built on the information of the binding pattern; empty for `oracle` and for the estimators without strata |
| pattern_error | error of predicting the binding pattern from the stratum: the share of the evaluation sample whose binding pattern differs from the most frequent binding pattern of the stratum; empty for `oracle` and for the estimators without strata |
| loss_patterns | width lost computed from the binding patterns of the strata, equal to `loss` up to rounding; empty for `oracle` and for the estimators without strata |
| seconds | running time of the row in seconds; rows computed in one call (`unit-terms` with `fitted-average`, the two thresholds of the rule for the number of strata) hold the time of the call |
| sim_ci_lower, sim_ci_upper | whole-sample 95% interval without strata, with a simultaneous critical value for the terms of a bound (4,000 normal draws with the estimated correlation of the terms); the same values in all rows of a replicate |
| sim975_ci_lower, sim975_ci_upper | the whole-sample interval without strata at the level 0.975 |
| comb_ci_lower, comb_ci_upper | combined 95% interval: the intersection of the interval `sel975_ci` with the interval `sim975_ci`; a lower limit above the upper limit marks an empty intersection |
| sel_pn_lower, sel_pn_upper, sel_ps_lower, sel_ps_upper | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: bounds on PN and on PS with binding terms selected out of fold, averaged over the two folds; values outside [0, 1] are kept; `sel_ps_lower` and `sel_ps_upper` are empty in 1 replicate of Experiment 1 and in 12 replicates of Experiment 7, in which the free-choice arm of a fold holds no person in the conditioning cell of PS |
| sel_pn_ci_lower, sel_pn_ci_upper, sel_ps_ci_lower, sel_ps_ci_upper | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: 95% interval for PN and for PS, the intersection of the Imbens-Manski intervals of the two folds, each at the level 0.975, cut to [0, 1] |
| arm_lower, arm_upper | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: PNS bounds with binding terms selected out of fold as sums over the design arms of mean scores, adjusted by the stratum proportions of the persons outside the fold, without merging of strata |
| arm_se_lower, arm_se_upper | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: standard errors of `arm_lower` and `arm_upper` in closed form, with the folds treated as independent |
| arm_ci_lower, arm_ci_upper | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: intersection of the Imbens-Manski intervals of the two folds of the sums of arm means, each at the level 0.975 |
| arm_avg_ci_lower, arm_avg_ci_upper | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: Imbens-Manski 95% interval built on `arm_lower`, `arm_upper` and their standard errors |
| `shrink0_*`, `shrink5_*`, `shrink50_*` | Experiments 1 and 7, rows of `plain` and `bottleneck-logistic`, with the endings `lower`, `upper`, `ci_lower` and `ci_upper`: the PNS bounds with binding terms selected out of fold and the intersection of the fold intervals, with the shrinkage weight of 0, 5 and 50 persons per design arm in the place of 20 persons |
| `minarm5_*`, `minarm10_*` | Experiments 1 and 7, rows of `plain` and `bottleneck-logistic`, with the endings `lower`, `upper`, `ci_lower` and `ci_upper`: the PNS bounds with binding terms selected out of fold and the intersection of the fold intervals, with the merging threshold of 5 and 10 persons of a design arm in a fold in the place of 2 persons |
| raw_lower, raw_upper, raw_se_lower, raw_se_upper, raw_ci_lower, raw_ci_upper | Experiments 1 to 5, rows of `unit-terms` and `unit-terms-boost`: the bounds with terms selected per person without the adjustment by fitted means, their standard errors in closed form and the intersection of the Imbens-Manski intervals of the two folds, each at the level 0.975 |
| agree_lower, agree_upper | Experiments 1 to 5, rows of `unit-terms` and `unit-terms-boost`: share of the evaluation sample whose selected lower term and whose selected upper term is the binding term at the exact distribution |
| fit_rmse | Experiments 1 to 5, rows of `unit-terms` and `unit-terms-boost`: error of the fitted distributions, the root of the mean, over the evaluation sample, of the squared Euclidean distance between the fitted and the exact distribution of the augmented outcome |
| cand_ci_lower, cand_ci_upper | Experiments 1 to 5, rows of `unit-terms` and `unit-terms-boost`: 95% interval from the selection among two candidates, no covariates and terms per person: the largest lower and the smallest upper confidence limit of a candidate, with one critical value per side at the level 0.975 |
| cand3_ci_lower, cand3_ci_upper | Experiments 1 to 5, rows of `unit-terms` and `unit-terms-boost`: 95% interval from the selection among three candidates, no covariates, terms per person and strata (`bottleneck-logistic` in Experiments 1 to 3; `bottleneck-k4` for `unit-terms` and `bottleneck-boost-k4` for `unit-terms-boost` in Experiments 4 and 5) |
| cand3_lower_choice, cand3_upper_choice | Experiments 1 to 5, rows of `unit-terms` and `unit-terms-boost`: candidate that gives the lower limit and the upper limit of the interval `cand3_ci`: 0 for no covariates, 1 for terms per person, 2 for strata |
| k_fold0, k_fold1 | Experiments 1 to 5, rows of `bottleneck-auto`, `bottleneck-auto1`, `bottleneck-boost-auto` and `bottleneck-boost-auto1`: number of strata chosen by the rule for the encoder of fold 0 and of fold 1 |
| ami_combined | Experiment 2, rows of `bottleneck`, `bottleneck-logistic`, `kmeans`, `kmeans-weighted`, `kmeans-fitted`, `term-pairs`, `effect-quantiles` and `reach-practice`: adjusted mutual information between the learned strata and the true combination of the two latent profiles |
| k_a_fold0, k_m_fold0, k_a_fold1, k_m_fold1 | Experiment 2, `reach-practice`: numbers of information reach and information practice strata of the encoders fitted for fold 0 and fold 1 |
| ami_access, ami_practice | Experiment 2, `reach-practice`: adjusted mutual information between the learned and the true information reach profile and between the learned and the true information practice profile, averaged over the folds |

### exp6-replicates.csv

One row per cell, replicate and clustering rule of Experiment 6.

| Column | Description |
|---|---|
| experiment | 6 |
| population, allocation, pi_choice, n | cell: population (`rare` or `balanced`), allocation of the design arms (0 for (1/3, 1/3, 1/3), 1 for (0.2, 0.2, 0.6), 2 for (0.4, 0.4, 0.2), in the order forced x' arm, forced x arm, free-choice arm), probability of the free-choice arm and sample size |
| k | number of strata, 3 |
| replicate | replicate number, from 0 |
| true_pns | true PNS of the simulated population |
| full_lower, full_upper | population PNS bounds stratified by the full covariates, averaged over the evaluation sample |
| none_lower, none_upper | population PNS bounds without strata |
| oracle_lower, oracle_upper | exact population PNS bounds stratified by the true latent profiles |
| estimator | clustering rule: `bottleneck`, `kmeans`, `kmeans-arm` or `kmeans-root` |
| error | message of a failed fit; empty otherwise |
| pop_lower, pop_upper | population PNS bounds of the stratifier on the evaluation sample |
| sel_lower, sel_upper | PNS bounds with binding terms selected out of fold, averaged over the two folds |
| sel_ci_lower, sel_ci_upper | 95% interval of the estimate with selected terms: the intersection of the Imbens-Manski intervals of the two folds, each at the level 0.975; a lower limit above the upper limit marks an empty intersection |
| info_c_v_given_t | conditional mutual information I(C; V \| T) between the covariates and the augmented outcome given the strata, in nats, on the evaluation sample |
| info_b_v_given_t | conditional mutual information I(B; V \| T) between the binding pattern and the augmented outcome given the strata, in nats, on the evaluation sample |
| pattern_error | error of predicting the binding pattern from the stratum: the share of the evaluation sample whose binding pattern differs from the most frequent binding pattern of the stratum |
| seconds | running time of the row in seconds |

### exp8-replicates.csv

One row per population, replicate, number of persons of the fit and estimator of Experiment 8.

| Column | Description |
|---|---|
| experiment | 8 |
| population | 1 for three latent profiles with the compositions of Experiment 1 at purity 0.85, 3 for the four latent profiles of Experiment 3 |
| k | number of strata: 3 in population 1, 4 in population 3 |
| fit_size | number of persons the first-stage model is fitted on |
| replicate | replicate number, from 0 |
| true_pns | true PNS of the simulated population |
| full_lower, full_upper | population PNS bounds stratified by the full covariates, averaged over the evaluation sample |
| none_lower, none_upper | population PNS bounds without strata |
| best_width | narrowest population width of the PNS bounds of as many strata as the population uses |
| margin_below_02, margin_below_05 | share of the evaluation sample with a margin below 0.02 and below 0.05 |
| fit_rmse | error of the fitted distributions, the root of the mean, over the evaluation sample, of the squared Euclidean distance between the fitted and the exact distribution of the augmented outcome |
| term_error | error of the fitted terms: the mean over the evaluation sample of the largest absolute error among the four lower and the four upper terms at the fitted distribution |
| within_margin | share of the evaluation sample whose margin is at most twice the largest absolute error of the fitted terms at the covariate vector |
| estimator | estimator label |
| error | message of a failed fit; empty otherwise |
| pop_lower, pop_upper | population PNS bounds of the stratifier on the evaluation sample; for `unit-terms`, the population value of the bounds with terms selected per person; for `fitted-average`, the population value of the average of fitted bounds |
| pattern_error | rows of the stratifiers: error of predicting the binding pattern from the stratum: the share of the evaluation sample whose binding pattern differs from the most frequent binding pattern of the stratum |
| seconds | running time of the row in seconds; `unit-terms` and `fitted-average` hold the time of one call |
| agree_lower, agree_upper | rows of `unit-terms`: share of the evaluation sample whose selected lower term and whose selected upper term is the binding term at the exact distribution |

### exp9-replicates.csv

One row per cell, replicate and estimator of Experiment 9.

| Column | Description |
|---|---|
| experiment | 9 |
| n, k | sample size and number of strata of `bottleneck-logistic`, 3 |
| replicate | replicate number, from 0 |
| true_pns | true PNS of the simulated population |
| full_lower, full_upper | population PNS bounds stratified by the full covariates, averaged over the evaluation sample |
| smallest_arm_probability | smallest probability of a design arm given the covariates over the evaluation sample |
| arm_share_0, arm_share_1, arm_share_2 | share of the sample in the forced x' arm, in the forced x arm and in the free-choice arm |
| estimator | estimator label: a stratifier with weights or without weights |
| error | message of a failed fit; empty otherwise |
| pop_lower, pop_upper | population value of the bounds: in the rows with weights, the population PNS bounds of the stratifier on the evaluation sample; in the rows without weights, the population value of the bounds computed without weights, with the distribution of a stratum in a design arm taken as the mean over the covariate distribution of the arm within the stratum |
| sel_lower, sel_upper | PNS bounds with binding terms selected out of fold as sums over the design arms of mean scores, adjusted by the stratum proportions of the persons outside the fold; in the rows with weights, the persons are weighted by the inverse of the probability of their design arm given the covariates |
| sel_se_lower, sel_se_upper | standard errors of `sel_lower` and `sel_upper` in closed form, with the folds treated as independent |
| sel_ci_lower, sel_ci_upper | 95% interval: the intersection of the Imbens-Manski intervals of the two folds, each at the level 0.975; a lower limit above the upper limit marks an empty intersection |
| seconds | running time of the row in seconds; the two rows of a stratifier hold the time of one call |
| sim_ci_lower, sim_ci_upper | whole-sample 95% interval without strata, with a simultaneous critical value for the terms of a bound, computed without weights; the same values in all rows of a replicate |

### exp1-cells.csv, exp2-cells.csv, exp3-cells.csv, exp4-cells.csv, exp5-cells.csv and exp7-cells.csv

One row per cell and estimator, over the replicates without failure. A column holds a mean over the replicates unless the description states a number, a share or a standard error. In the patterns `*_ci_width`, `*_covers_truth`, `*_covers_lower_end` and `*_covers_upper_end` the asterisk stands for the prefix of an interval for the PNS: `plug`, `sel`, `selavg`, `selnorm`, `sim`, `comb`, `cand`, `cand3`, `raw`, `arm`, `armavg`, `shrink0`, `shrink5`, `shrink50`, `minarm5` and `minarm10`. The first table of prefixes names the experiments of every prefix; a description that names experiments limits the column to the tables of the named experiments.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| replicates | number of replicates without failure |
| pop_lower, pop_upper | mean population PNS bounds of the estimator: the bounds of the stratifier on the evaluation sample; for `oracle`, the exact bounds of the true latent profiles; for `unit-terms` and `unit-terms-boost`, the population value of the bounds with terms selected per person; for `fitted-average` and `fitted-average-boost`, the population value of the average of fitted bounds |
| pop_width | mean width of the population PNS bounds of the estimator |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| full_lower, full_upper | mean population PNS bounds stratified by the full covariates |
| full_width | mean width of the population PNS bounds stratified by the full covariates |
| oracle_width | mean width of the exact population PNS bounds stratified by the true latent profiles; empty in Experiments 4 and 5 |
| best_width_2, best_width_3, best_width_4, best_width_6 | mean narrowest population width of the PNS bounds of two, three, four and six strata: the minimum over the sets of as many pairs of terms of the mean, over the evaluation sample, of the smallest width of a chosen pair; `best_width_6` in Experiments 4 and 5 |
| best_width | mean narrowest population width of as many strata as the cell uses: `best_width_2` for k = 2, `best_width_3` for k = 3 and `best_width_4` for k = 4 |
| plain_pop_width | population width without strata: `pop_width` of `plain` in the cell |
| share_of_full_gain | (population width without strata - pop_width) / (population width without strata - full_width), from the means of the cell; empty when the two reference widths coincide |
| share_of_oracle_gain, share_of_best_gain | the share of `share_of_full_gain` with `oracle_width` and with `best_width` in the place of `full_width` |
| pop_pn_width, pop_ps_width, full_pn_width, full_ps_width | mean widths of the population bounds on PN and PS of the stratifier and of the full covariates |
| valid_pns, valid_pn, valid_ps | share of replicates whose population bounds contain the true PNS, PN and PS (tolerance 0.001 for the Monte Carlo error of the evaluation sample); for the estimators without strata, `valid_pns` concerns the population value of the estimate |
| binding_patterns | mean number of pairs of binding lower and upper term of the PNS bounds that hold at least 1% of the evaluation sample |
| margin_below_02, margin_below_05 | mean share of the evaluation sample with a margin below 0.02 and below 0.05 |
| strata | mean number of strata of the plug-in estimate after merging strata with an expected size below five persons |
| sel_strata | mean of the largest number of strata of a fold after merging strata with fewer than two persons of a design arm |
| incompatible | mean number of strata whose estimated margins violate P(Y_x = y) ≥ P(X = x, Y = y) for some value x of the treatment and y of the outcome |
| info_c_v_given_t | mean conditional mutual information I(C; V \| T) between the covariates and the augmented outcome given the strata, in nats |
| information_bound | mean of kappa * sqrt(I(C; V \| T) / 2) with kappa = 6, the bound of the paper's theorem on the width lost by compression |
| loss | mean width lost relative to the full covariates, (full_lower - pop_lower) + (pop_upper - full_upper) |
| info_b_v_given_t | mean conditional mutual information I(B; V \| T) between the binding pattern and the augmented outcome given the strata, in nats |
| pattern_bound | mean of kappa * sqrt(I(B; V \| T) / 2) with kappa = 6, the bound built on the information of the binding pattern |
| pattern_error | mean error of predicting the binding pattern from the stratum: the share of the evaluation sample whose binding pattern differs from the most frequent binding pattern of the stratum |
| pattern_ratio | mean ratio of the width lost to `pattern_bound`, over the replicates with a pattern bound above 1e-9 |
| information_share | mean ratio of I(B; V \| T) to I(C; V \| T), over the replicates with a positive I(C; V \| T) |
| loss_identity_gap | mean absolute difference between the width lost and the width lost computed from the binding patterns of the strata |
| seconds | mean running time in seconds |
| plug_width, sel_width, raw_width, arm_width | mean width of the estimated PNS bounds |
| plug_width_se, sel_width_se | Monte Carlo standard error of the mean width of the estimated PNS bounds |
| plug_err_lower, plug_err_upper, sel_err_lower, sel_err_upper | mean signed error of the estimated endpoints against the population endpoints of the same estimator |
| plug_contains, sel_contains, raw_contains, arm_contains | share of replicates whose estimated bounds contain the true PNS |
| `*_ci_width` | mean width of the 95% interval |
| sel_ci_width_se, comb_ci_width_se | Monte Carlo standard error of the mean width of the 95% interval |
| `*_covers_truth` | share of replicates whose interval contains the true PNS |
| `*_covers_lower_end`, `*_covers_upper_end` | share of replicates whose interval contains the lower end and the upper end of the identified set |
| sel_pn_width, sel_ps_width | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: mean width of the bounds on PN and on PS with binding terms selected out of fold |
| sel_pn_ci_width, sel_ps_ci_width | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: mean width of the 95% interval for PN and for PS |
| sel_pn_covers_truth, sel_ps_covers_truth | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: share of replicates whose interval contains the true PN and the true PS |
| sel_pn_covers_lower_end, sel_pn_covers_upper_end, sel_ps_covers_lower_end, sel_ps_covers_upper_end | Experiments 1, 2, 3 and 7, rows of `plain` and `bottleneck-logistic`: share of replicates whose interval contains the lower end and the upper end of the population bounds of the full covariates on PN and on PS |
| agree_lower, agree_upper | Experiments 1 to 5, rows of `unit-terms` and `unit-terms-boost`: mean share of the evaluation sample whose selected lower term and whose selected upper term is the binding term at the exact distribution |
| fit_rmse | Experiments 1 to 5, rows of `unit-terms` and `unit-terms-boost`: mean error of the fitted distributions, the root of the mean, over the evaluation sample, of the squared Euclidean distance between the fitted and the exact distribution of the augmented outcome |
| k_fold0, k_fold1 | Experiments 1 to 5, rows of `bottleneck-auto`, `bottleneck-auto1`, `bottleneck-boost-auto` and `bottleneck-boost-auto1`: mean number of strata chosen by the rule for the encoder of fold 0 and of fold 1 |
| average_err_lower, average_err_upper | rows of `fitted-average` and `fitted-average-boost`: mean of the population value of the average of fitted bounds minus the population bound of the full covariates, for the lower and for the upper endpoint |
| average_negative_width | rows of `fitted-average` and `fitted-average-boost`: share of replicates whose estimated upper endpoint lies below the estimated lower endpoint |
| ami_combined, ami_access, ami_practice | Experiment 2: mean adjusted mutual information between the learned strata and the true combination of the two latent profiles (`ami_combined`), and for `reach-practice` between the learned and the true information reach profile (`ami_access`) and between the learned and the true information practice profile (`ami_practice`) |

### exp6-cells.csv

One row per cell and clustering rule of Experiment 6, with means over the 200 replicates.

| Column | Description |
|---|---|
| population, allocation, pi_choice, n | cell: population (`rare` or `balanced`), allocation of the design arms (0 for (1/3, 1/3, 1/3), 1 for (0.2, 0.2, 0.6), 2 for (0.4, 0.4, 0.2), in the order forced x' arm, forced x arm, free-choice arm), probability of the free-choice arm and sample size |
| estimator | clustering rule: `bottleneck`, `kmeans`, `kmeans-arm` or `kmeans-root` |
| experiment, k | the experiment, 6, and the number of strata, 3 |
| replicate | mean of the replicate numbers 0 to 199, 99.5 in every row |
| true_pns | mean true PNS of the simulated populations |
| full_lower, full_upper | mean population PNS bounds stratified by the full covariates |
| none_lower, none_upper | mean population PNS bounds without strata |
| oracle_lower, oracle_upper | mean exact population PNS bounds stratified by the true latent profiles |
| pop_lower, pop_upper | mean population PNS bounds of the stratifier on the evaluation sample |
| sel_lower, sel_upper | mean PNS bounds with binding terms selected out of fold |
| sel_ci_lower, sel_ci_upper | mean limits of the 95% interval, the intersection of the fold intervals |
| info_c_v_given_t | mean conditional mutual information I(C; V \| T) between the covariates and the augmented outcome given the strata, in nats |
| info_b_v_given_t | mean conditional mutual information I(B; V \| T) between the binding pattern and the augmented outcome given the strata, in nats |
| pattern_error | mean error of predicting the binding pattern from the stratum: the share of the evaluation sample whose binding pattern differs from the most frequent binding pattern of the stratum |
| seconds | mean running time in seconds |
| pop_width | mean width of the population PNS bounds of the stratifier |
| none_width, full_width | mean widths of the population PNS bounds without strata and of the full covariates |
| share_of_full_gain | mean over the replicates of (none_width - pop_width) / (none_width - full_width), the share of the narrowing from no strata to the full covariates within a replicate; a replicate with coinciding reference widths is left out of the mean |

### q1-validity.csv

One row per experiment and estimator, Experiments 1 to 5.

| Column | Description |
|---|---|
| experiment, estimator | experiment and estimator label |
| replicates | number of replicates without failure, pooled over the cells of the experiment |
| valid_pns, valid_pn, valid_ps | share of replicates whose population bounds contain the true PNS, PN and PS (tolerance 0.001 for the Monte Carlo error of the evaluation sample); for the estimators without strata, `valid_pns` concerns the population value of the estimate |

### q2-widths.csv

One row per cell and estimator, Experiments 1 to 5.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| replicates | number of replicates without failure |
| pop_lower, pop_upper | mean population PNS bounds of the estimator: the bounds of the stratifier on the evaluation sample; for `oracle`, the exact bounds of the true latent profiles; for `unit-terms` and `unit-terms-boost`, the population value of the bounds with terms selected per person; for `fitted-average` and `fitted-average-boost`, the population value of the average of fitted bounds |
| pop_width | mean width of the population PNS bounds of the estimator |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| full_width | mean width of the population PNS bounds stratified by the full covariates |
| oracle_width | mean width of the exact population PNS bounds stratified by the true latent profiles; empty in Experiments 4 and 5 |
| best_width | mean narrowest population width of as many strata as the cell uses: `best_width_2` for k = 2, `best_width_3` for k = 3 and `best_width_4` for k = 4 |
| best_width_2, best_width_3, best_width_4, best_width_6 | mean narrowest population width of the PNS bounds of two, three, four and six strata: the minimum over the sets of as many pairs of terms of the mean, over the evaluation sample, of the smallest width of a chosen pair; `best_width_6` in Experiments 4 and 5 |
| share_of_full_gain | (population width without strata - pop_width) / (population width without strata - full_width), from the means of the cell; empty when the two reference widths coincide |
| share_of_oracle_gain, share_of_best_gain | the share of `share_of_full_gain` with `oracle_width` and with `best_width` in the place of `full_width` |
| pop_pn_width, full_pn_width, pop_ps_width, full_ps_width | mean widths of the population bounds on PN and PS of the stratifier and of the full covariates |
| binding_patterns | mean number of pairs of binding lower and upper term of the PNS bounds that hold at least 1% of the evaluation sample |
| margin_below_02, margin_below_05 | mean share of the evaluation sample with a margin below 0.02 and below 0.05 |

### q2-paired.csv and q7-paired-intervals.csv

One row per cell and pair of estimators, Experiments 1 to 5. `q2-paired.csv` compares the population widths (`pop_width`) and `q7-paired-intervals.csv` the widths of the interval `sel`. The pairs of `q2-paired.csv` are `bottleneck` with `kmeans-weighted`, `bottleneck-unweighted` and `bottleneck-logistic`; `bottleneck-logistic` with `kmeans-fitted`, `effect-quantiles`, `term-pairs` and `term-pairs-soft`; `reach-practice` with `bottleneck`, `bottleneck-logistic`, `kmeans-fitted`, `kmeans-groups` and `bottleneck-groups`; `bottleneck-groups` with `kmeans-groups`; `unit-terms` with `bottleneck-logistic` and `bottleneck-k4`; `unit-terms-boost` with `bottleneck-boost-k4`; `bottleneck-k4` with `kmeans-k4`; and `bottleneck-boost-k4` with `bottleneck-k4`. The pairs of `q7-paired-intervals.csv` are `unit-terms` with `bottleneck-logistic` and `bottleneck-k4`, and `unit-terms-boost` with `bottleneck-boost-k4`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| first, second | pair of estimators |
| replicates | number of replicates with both estimators |
| difference, se | mean paired difference of the widths, first minus second, and its standard error |
| first_smaller | share of replicates in which the first estimator has the smaller width |

### q3-finite-sample.csv

One row per cell and estimator, Experiments 1 to 5.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| replicates | number of replicates without failure |
| pop_width | mean width of the population PNS bounds of the estimator |
| plug_width, sel_width | mean width of the estimated PNS bounds |
| plug_width_se, sel_width_se | Monte Carlo standard error of the mean width of the estimated PNS bounds |
| plug_err_lower, plug_err_upper, sel_err_lower, sel_err_upper | mean signed error of the estimated endpoints against the population endpoints of the same estimator |
| plug_contains, sel_contains | share of replicates whose estimated bounds contain the true PNS |
| plug_ci_width, sel_ci_width, selavg_ci_width, comb_ci_width, sim_ci_width | mean width of the 95% interval |
| sel_ci_width_se, comb_ci_width_se | Monte Carlo standard error of the mean width of the 95% interval |
| plug_covers_truth, sel_covers_truth, selavg_covers_truth, comb_covers_truth, sim_covers_truth | share of replicates whose interval contains the true PNS |
| plug_covers_lower_end, plug_covers_upper_end, sel_covers_lower_end, sel_covers_upper_end, selavg_covers_lower_end, selavg_covers_upper_end, comb_covers_lower_end, comb_covers_upper_end, sim_covers_lower_end, sim_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |
| sel_pn_width, sel_ps_width | Experiments 1 to 3, rows of `plain` and `bottleneck-logistic`: mean width of the bounds on PN and on PS with binding terms selected out of fold |
| sel_pn_ci_width, sel_ps_ci_width | Experiments 1 to 3, rows of `plain` and `bottleneck-logistic`: mean width of the 95% interval for PN and for PS |
| sel_pn_covers_truth, sel_ps_covers_truth | Experiments 1 to 3, rows of `plain` and `bottleneck-logistic`: share of replicates whose interval contains the true PN and the true PS |
| sel_pn_covers_lower_end, sel_pn_covers_upper_end, sel_ps_covers_lower_end, sel_ps_covers_upper_end | Experiments 1 to 3, rows of `plain` and `bottleneck-logistic`: share of replicates whose interval contains the lower end and the upper end of the population bounds of the full covariates on PN and on PS |

### q3-coverage.csv

One row per experiment, group of cells, estimator and sample size, Experiments 1 to 5, with the replicates of the cells of a group pooled.

| Column | Description |
|---|---|
| experiment, narrowing_available | experiment and group of cells: `narrowing_available` is True for the cells in which the full covariates narrow the population bounds without strata by more than 0.001 |
| estimator, n | estimator label and sample size |
| replicates | number of replicates without failure, pooled over the cells of the group |
| plug_contains, sel_contains | share of replicates whose estimated bounds contain the true PNS |
| plug_covers_truth, sel_covers_truth, selavg_covers_truth, comb_covers_truth, sim_covers_truth | share of replicates whose interval contains the true PNS |
| plug_covers_lower_end, plug_covers_upper_end, sel_covers_lower_end, sel_covers_upper_end, selavg_covers_lower_end, selavg_covers_upper_end, comb_covers_lower_end, comb_covers_upper_end, sim_covers_lower_end, sim_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |

### q4-information-bound.csv

One row per experiment and stratifier built from the covariates, Experiments 1 to 5, over the replicates with a positive information bound. The largest possible loss of a replicate is the population width without strata minus the population width of the full covariates.

| Column | Description |
|---|---|
| experiment, estimator | experiment and estimator label |
| replicates | number of replicates with a positive information bound, pooled over the cells of the experiment |
| ratio_max, ratio_median | largest and median ratio of the width lost relative to the full covariates to the information bound kappa * sqrt(I(C; V \| T) / 2), kappa = 6 |
| bound_min, bound_mean | smallest and mean information bound |
| loss_mean | mean width lost relative to the full covariates |
| largest_loss_max | largest value of the largest possible loss |
| bound_below_largest_loss | share of replicates in which the information bound lies below the largest possible loss |
| pattern_ratio_max, pattern_ratio_median | largest and median ratio of the width lost to the bound built on the information of the binding pattern, kappa * sqrt(I(B; V \| T) / 2), over the replicates with a pattern bound above 1e-9 |
| pattern_bound_min, pattern_bound_mean | smallest and mean bound built on the information of the binding pattern |
| pattern_bound_below_largest_loss | share of replicates in which the bound built on the information of the binding pattern lies below the largest possible loss |
| information_share | mean ratio of I(B; V \| T) to I(C; V \| T), over the replicates with a positive I(C; V \| T) |
| pattern_error | mean error of predicting the binding pattern from the stratum: the share of the evaluation sample whose binding pattern differs from the most frequent binding pattern of the stratum |
| loss_identity_gap_max | largest absolute difference between the width lost and the width lost computed from the binding patterns of the strata |

### q5-two-group.csv

One row per cell and estimator of Experiment 2.

| Column | Description |
|---|---|
| decoy, n | cell: decoy structure (True when present) and sample size |
| estimator | estimator label |
| replicates | number of replicates without failure |
| pop_width | mean width of the population PNS bounds of the estimator |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| full_width | mean width of the population PNS bounds stratified by the full covariates |
| oracle_width | mean width of the exact population PNS bounds stratified by the true latent profiles |
| best_width | mean narrowest population width of the PNS bounds of four strata, the number of strata of the cell: the minimum over the sets of four pairs of terms of the mean, over the evaluation sample, of the smallest width of a chosen pair |
| share_of_full_gain | (population width without strata - pop_width) / (population width without strata - full_width), from the means of the cell; empty when the two reference widths coincide |
| share_of_oracle_gain, share_of_best_gain | the share of `share_of_full_gain` with `oracle_width` and with `best_width` in the place of `full_width` |
| plug_width, sel_width | mean width of the estimated PNS bounds |
| sel_ci_width, comb_ci_width | mean width of the 95% interval |
| sel_covers_truth | share of replicates whose interval contains the true PNS |
| sel_covers_lower_end, sel_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |
| ami_combined, ami_access, ami_practice | mean adjusted mutual information between the learned strata and the true combination of the two latent profiles (`ami_combined`), and for `reach-practice` between the learned and the true information reach profile (`ami_access`) and between the learned and the true information practice profile (`ami_practice`) |

### q6-mixed-sign.csv

One row per cell and estimator of Experiment 3.

| Column | Description |
|---|---|
| decoy, n | cell: decoy structure (True when present) and sample size |
| estimator | estimator label |
| replicates | number of replicates without failure |
| pop_lower, pop_upper | mean population PNS bounds of the estimator: the bounds of the stratifier on the evaluation sample; for `oracle`, the exact bounds of the true latent profiles; for `unit-terms` and `unit-terms-boost`, the population value of the bounds with terms selected per person; for `fitted-average` and `fitted-average-boost`, the population value of the average of fitted bounds |
| pop_width | mean width of the population PNS bounds of the estimator |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| full_lower, full_upper | mean population PNS bounds stratified by the full covariates |
| full_width | mean width of the population PNS bounds stratified by the full covariates |
| oracle_width | mean width of the exact population PNS bounds stratified by the true latent profiles |
| best_width | mean narrowest population width of the PNS bounds of four strata, the number of strata of the cell: the minimum over the sets of four pairs of terms of the mean, over the evaluation sample, of the smallest width of a chosen pair |
| share_of_full_gain | (population width without strata - pop_width) / (population width without strata - full_width), from the means of the cell; empty when the two reference widths coincide |
| share_of_oracle_gain, share_of_best_gain | the share of `share_of_full_gain` with `oracle_width` and with `best_width` in the place of `full_width` |
| plug_width, sel_width | mean width of the estimated PNS bounds |
| sel_ci_width, comb_ci_width | mean width of the 95% interval |
| sel_covers_truth | share of replicates whose interval contains the true PNS |
| sel_covers_lower_end, sel_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |

### q7-without-strata.csv

One row per cell and estimator, Experiments 1 to 5, for `plain`, `bottleneck-logistic`, `bottleneck-k4`, `bottleneck-boost-k4`, `unit-terms`, `unit-terms-boost`, `fitted-average` and `fitted-average-boost`. The columns of the intervals carry the prefixes `plug`, `sel`, `selavg`, `selnorm`, `cand`, `cand3`, `raw` and `comb`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| replicates | number of replicates without failure |
| pop_lower, pop_upper | mean population PNS bounds of the estimator: the bounds of the stratifier on the evaluation sample; for `oracle`, the exact bounds of the true latent profiles; for `unit-terms` and `unit-terms-boost`, the population value of the bounds with terms selected per person; for `fitted-average` and `fitted-average-boost`, the population value of the average of fitted bounds |
| pop_width | mean width of the population PNS bounds of the estimator |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| share_of_full_gain | (population width without strata - pop_width) / (population width without strata - full_width), from the means of the cell; empty when the two reference widths coincide |
| valid_pns | share of replicates whose population bounds contain the true PNS (tolerance 0.001 for the Monte Carlo error of the evaluation sample); for the estimators without strata, `valid_pns` concerns the population value of the estimate |
| agree_lower, agree_upper | rows of `unit-terms` and `unit-terms-boost`: mean share of the evaluation sample whose selected lower term and whose selected upper term is the binding term at the exact distribution |
| fit_rmse | rows of `unit-terms` and `unit-terms-boost`: mean error of the fitted distributions, the root of the mean, over the evaluation sample, of the squared Euclidean distance between the fitted and the exact distribution of the augmented outcome |
| sel_width, raw_width, plug_width | mean width of the estimated PNS bounds |
| plug_contains | share of replicates whose estimated bounds contain the true PNS |
| average_err_lower, average_err_upper | rows of `fitted-average` and `fitted-average-boost`: mean of the population value of the average of fitted bounds minus the population bound of the full covariates, for the lower and for the upper endpoint |
| average_negative_width | rows of `fitted-average` and `fitted-average-boost`: share of replicates whose estimated upper endpoint lies below the estimated lower endpoint |
| plug_ci_width, sel_ci_width, selavg_ci_width, selnorm_ci_width, cand_ci_width, cand3_ci_width, raw_ci_width, comb_ci_width | mean width of the 95% interval |
| plug_covers_truth, sel_covers_truth, selavg_covers_truth, selnorm_covers_truth, cand_covers_truth, cand3_covers_truth, raw_covers_truth, comb_covers_truth | share of replicates whose interval contains the true PNS |
| plug_covers_lower_end, plug_covers_upper_end, sel_covers_lower_end, sel_covers_upper_end, selavg_covers_lower_end, selavg_covers_upper_end, selnorm_covers_lower_end, selnorm_covers_upper_end, cand_covers_lower_end, cand_covers_upper_end, cand3_covers_lower_end, cand3_covers_upper_end, raw_covers_lower_end, raw_covers_upper_end, comb_covers_lower_end, comb_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |

### q8-graded-interaction.csv

One row per cell and estimator of Experiments 4 and 5.

| Column | Description |
|---|---|
| experiment, n | cell: experiment and sample size |
| estimator | estimator label |
| replicates | number of replicates without failure |
| pop_width | mean width of the population PNS bounds of the estimator |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| full_width | mean width of the population PNS bounds stratified by the full covariates |
| best_width_2, best_width_3, best_width_4, best_width_6 | mean narrowest population width of the PNS bounds of two, three, four and six strata: the minimum over the sets of as many pairs of terms of the mean, over the evaluation sample, of the smallest width of a chosen pair |
| share_of_full_gain | (population width without strata - pop_width) / (population width without strata - full_width), from the means of the cell; empty when the two reference widths coincide |
| valid_pns, valid_pn, valid_ps | share of replicates whose population bounds contain the true PNS, PN and PS (tolerance 0.001 for the Monte Carlo error of the evaluation sample); for the estimators without strata, `valid_pns` concerns the population value of the estimate |
| sel_width | mean width of the estimated PNS bounds |
| sel_ci_width, comb_ci_width, sim_ci_width | mean width of the 95% interval |
| sel_covers_truth, comb_covers_truth | share of replicates whose interval contains the true PNS |
| sel_covers_lower_end, sel_covers_upper_end, comb_covers_lower_end, comb_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |
| k_fold0, k_fold1 | rows of `bottleneck-auto`, `bottleneck-auto1`, `bottleneck-boost-auto` and `bottleneck-boost-auto1`: mean number of strata chosen by the rule for the encoder of fold 0 and of fold 1 |
| binding_patterns | mean number of pairs of binding lower and upper term of the PNS bounds that hold at least 1% of the evaluation sample |
| margin_below_02, margin_below_05 | mean share of the evaluation sample with a margin below 0.02 and below 0.05 |

### q9-clustering-rule.csv

One row per cell and clustering rule of Experiment 6.

| Column | Description |
|---|---|
| population, allocation, pi_choice, n | cell: population (`rare` or `balanced`), allocation of the design arms (0 for (1/3, 1/3, 1/3), 1 for (0.2, 0.2, 0.6), 2 for (0.4, 0.4, 0.2), in the order forced x' arm, forced x arm, free-choice arm), probability of the free-choice arm and sample size |
| estimator | clustering rule: `bottleneck`, `kmeans`, `kmeans-arm` or `kmeans-root` |
| replicates | number of replicates without failure |
| pop_width | mean width of the population PNS bounds of the stratifier |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| none_width, full_width | mean widths of the population PNS bounds without strata and of the full covariates |
| share_of_full_gain | mean over the replicates of (none_width - pop_width) / (none_width - full_width), the share of the narrowing from no strata to the full covariates within a replicate; a replicate with coinciding reference widths is left out of the mean |
| pattern_error | mean error of predicting the binding pattern from the stratum: the share of the evaluation sample whose binding pattern differs from the most frequent binding pattern of the stratum |
| difference, difference_se | rows of `kmeans`, `kmeans-arm` and `kmeans-root`: mean paired difference of the population widths, `bottleneck` minus the rule of the row, and its standard error |
| bottleneck_narrower | rows of `kmeans`, `kmeans-arm` and `kmeans-root`: share of replicates in which `bottleneck` has the narrower population bounds |

### q10-number-of-strata.csv

One row per cell and estimator, for the cells of Experiment 1 with three latent profiles and decoy structure and the cells of Experiments 3, 4 and 5, and for `plain`, `bottleneck-logistic`, the bottleneck with a fixed number of strata and the rule for the number of strata.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| replicates | number of replicates without failure |
| pop_width | mean width of the population PNS bounds of the estimator |
| sel_width | mean width of the estimated PNS bounds |
| sel_ci_width, comb_ci_width | mean width of the 95% interval |
| sel_covers_truth, comb_covers_truth | share of replicates whose interval contains the true PNS |
| sel_covers_lower_end, sel_covers_upper_end, comb_covers_lower_end, comb_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |
| k_fold0, k_fold1 | rows of `bottleneck-auto`, `bottleneck-auto1`, `bottleneck-boost-auto` and `bottleneck-boost-auto1`: mean number of strata chosen by the rule for the encoder of fold 0 and of fold 1 |
| chosen_1, chosen_2, chosen_3, chosen_4, chosen_5, chosen_6 | rows of `bottleneck-auto`, `bottleneck-auto1`, `bottleneck-boost-auto` and `bottleneck-boost-auto1`: share of the fold encoders with 1, 2, 3, 4, 5 and 6 strata chosen by the rule, the two fold encoders of every replicate counted |

### q11-sensitivity.csv

One row per cell, estimator and interval, for the cells of Experiments 1 and 7 and the estimators `plain` and `bottleneck-logistic`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment (1 or 7), purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of latent profiles |
| estimator | estimator label |
| interval | prefix of the interval: `sel`, `shrink0`, `shrink5`, `shrink50`, `minarm5`, `minarm10`, `arm`, `armavg`, `selnorm`, `selavg` or `comb` |
| replicates | number of replicates with the interval |
| ci_width | mean width of the 95% interval |
| covers_truth | share of replicates whose interval contains the true PNS |
| covers_lower_end, covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |
| covers_truth_se, covers_lower_end_se, covers_upper_end_se | Monte Carlo standard errors of the three shares, sqrt(p * (1 - p) / replicates) for a share p |

### q11-coverage-reference.csv

One row per interval and threshold. An entry is the coverage of one end of the identified set by the interval of one estimator in one cell of Experiments 1 to 3; every interval is summarized over the same estimators, those with all four intervals.

| Column | Description |
|---|---|
| interval | prefix of the interval: `plug`, `sel`, `selavg` or `comb` |
| entries | number of entries |
| threshold | coverage threshold: 0.90, 0.91, 0.92 or 0.93 |
| observed | number of entries with a coverage at or below the threshold |
| expected | number of entries expected at or below the threshold when every entry has the coverage 0.95 exactly |
| mean_coverage, lowest | mean and lowest coverage over the entries |

### q12-estimation-error.csv and exp8-cells.csv

The two files hold one table: one row per population, number of persons of the fit and estimator of Experiment 8.

| Column | Description |
|---|---|
| population | 1 for three latent profiles with the compositions of Experiment 1 at purity 0.85 (three strata), 3 for the four latent profiles of Experiment 3 (four strata) |
| fit_size | number of persons the first-stage model is fitted on |
| estimator | estimator label |
| replicates | number of replicates without failure |
| pop_width | mean width of the population PNS bounds of the estimator: the bounds of the stratifier on the evaluation sample; for `unit-terms`, the population value of the bounds with terms selected per person; for `fitted-average`, the population value of the average of fitted bounds |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| none_width, full_width | mean widths of the population PNS bounds without strata and of the full covariates |
| best_width | mean narrowest population width of the PNS bounds of as many strata as the population uses |
| share_of_full_gain | mean over the replicates of (none_width - pop_width) / (none_width - full_width), the share of the narrowing from no strata to the full covariates within a replicate; a replicate with coinciding reference widths is left out of the mean |
| fit_rmse | mean error of the fitted distributions, the root of the mean, over the evaluation sample, of the squared Euclidean distance between the fitted and the exact distribution of the augmented outcome |
| term_error | mean error of the fitted terms: the mean over the evaluation sample of the largest absolute error among the four lower and the four upper terms at the fitted distribution |
| within_margin | mean share of the evaluation sample whose margin is at most twice the largest absolute error of the fitted terms at the covariate vector |
| pattern_error | rows of the stratifiers: mean error of predicting the binding pattern from the stratum: the share of the evaluation sample whose binding pattern differs from the most frequent binding pattern of the stratum |
| agree_lower, agree_upper | rows of `unit-terms`: mean share of the evaluation sample whose selected lower term and whose selected upper term is the binding term at the exact distribution |
| margin_below_02, margin_below_05 | mean share of the evaluation sample with a margin below 0.02 and below 0.05 |

### q13-design-arms.csv and exp9-cells.csv

The two files hold one table: one row per cell and estimator of Experiment 9.

| Column | Description |
|---|---|
| n | sample size |
| estimator | estimator label: a stratifier with weights or without weights |
| replicates | number of replicates without failure |
| true_pns | mean true PNS of the simulated populations |
| full_lower, full_upper | mean population PNS bounds stratified by the full covariates |
| pop_lower, pop_upper | mean population value of the bounds: in the rows with weights, the population PNS bounds of the stratifier on the evaluation sample; in the rows without weights, the population value of the bounds computed without weights, with the distribution of a stratum in a design arm taken as the mean over the covariate distribution of the arm within the stratum |
| pop_width | mean width of the population value of the bounds |
| valid_pns | share of replicates whose population value of the bounds contains the true PNS (tolerance 0.001 for the Monte Carlo error of the evaluation sample) |
| sel_lower, sel_upper | mean PNS bounds with binding terms selected out of fold as sums over the design arms of mean scores; in the rows with weights, the persons are weighted by the inverse of the probability of their design arm given the covariates |
| sel_width | mean width of the estimated PNS bounds |
| sel_contains | share of replicates whose estimated bounds contain the true PNS |
| sel_ci_width | mean width of the 95% interval |
| sel_covers_truth | share of replicates whose interval contains the true PNS |
| sel_covers_lower_end, sel_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |
| smallest_arm_probability | mean of the smallest probability of a design arm given the covariates over the evaluation sample |

### exp1-added-replicates.csv, exp2-added-replicates.csv, exp3-added-replicates.csv, exp4-added-replicates.csv, exp5-added-replicates.csv and exp7-added-replicates.csv

One row per cell, replicate and estimator of Q14 to Q17. A description that names experiments or estimators limits the column to the named tables and rows. The columns of fold 2, fold 3 and fold 4 stand in the tables of Experiments 1 and 4 and are filled in the rows of `clusters-tuned-f5` and `person-classes-f5`. The rows of `labels-clusters`, `labels-classes` and `labels-classes-person` hold the columns of the cell and of the replicate, `estimator`, `error`, `folds`, `seconds` and the columns from `labels` to `label2_full_upper`; every other row holds the estimates and the intervals of a selection rule per fold. An estimate of a bound outside [0, 1] is kept, and the limits of every interval are cut to [0, 1].

The columns from `true_pns` to `sim975_ci_upper` hold the quantities of the columns with the same names in `exp1-replicates.csv` to `exp5-replicates.csv` and `exp7-replicates.csv`, computed again from the same data set. In Experiments 1, 2, 3 and 7 the estimates, the standard errors and the two intervals of `one-stratum` are the quantities of the columns `arm_lower`, `arm_upper`, `arm_se_lower`, `arm_se_upper`, `arm_ci_lower`, `arm_ci_upper`, `arm_avg_ci_lower` and `arm_avg_ci_upper` in the rows of `plain`. In all 21,000 replicates the repeated values agree with the stored rows up to 2e-14.

The intervals follow the second table of prefixes. The limits of the pooled interval `selavg` stand in the columns `sel_avg_ci_lower` and `sel_avg_ci_upper`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5); the estimators of Q14 to Q17 choose their numbers of strata and classes inside the fitting fold, and every row keeps the number of the cell; purity is 0 in Experiment 3, whose compositions are given in the protocol, and empty in Experiments 4 and 5 |
| replicate | replicate number, from 0 |
| true_pns, true_pn, true_ps | true PNS, PN and PS of the simulated population |
| full_lower, full_upper | population PNS bounds stratified by the full covariates, averaged over the evaluation sample |
| full_pn_lower, full_pn_upper, full_ps_lower, full_ps_upper | population bounds on PN and PS stratified by the full covariates |
| sim_ci_lower, sim_ci_upper | whole-sample 95% interval without strata, with a simultaneous critical value for the terms of a bound (4,000 normal draws with the estimated correlation of the terms); the same values in all rows of a replicate |
| sim975_ci_lower, sim975_ci_upper | the whole-sample interval without strata at the level 0.975 |
| eval_log_prob_exact | mean, over the evaluation sample, of the log probability of the observed cell of a person given the design arm at the exact distribution of the augmented outcome; the value of `eval_log_prob` for a first-stage model without error |
| estimator | estimator label |
| error | message of a failed fit; empty otherwise |
| folds | number of folds of the estimator: 2, and 5 in the rows of `clusters-tuned-f5` and `person-classes-f5` |
| sel_lower, sel_upper | PNS bounds of the estimator: sums over the design arms of the mean scores of the selected terms over all persons, adjusted by the fitted means of the scores; every person carries the terms of the selection rule of the fold of the person, a map fitted on the persons outside the fold |
| sel_se_lower, sel_se_upper | standard errors of `sel_lower` and `sel_upper` in closed form, with the folds treated as independent |
| sel_ci_lower, sel_ci_upper | 95% interval: the intersection of the Imbens-Manski intervals of the folds, each at the level 1 - 0.05 / F for F folds (0.975 for two folds, 0.99 for five folds); a lower limit above the upper limit marks an empty intersection |
| sel_avg_ci_lower, sel_avg_ci_upper | pooled interval: Imbens-Manski 95% interval built on `sel_lower`, `sel_upper` and their standard errors |
| sel975_ci_lower, sel975_ci_upper | intersection of the Imbens-Manski intervals of the folds, each at the level 1 - 0.025 / F (0.9875 for two folds, 0.995 for five folds) |
| sel_avg975_ci_lower, sel_avg975_ci_upper | the pooled interval at the level 0.975 |
| comb_ci_lower, comb_ci_upper | combined 95% interval: the intersection of the interval `sel975_ci` with the interval `sim975_ci`; a lower limit above the upper limit marks an empty intersection |
| combavg_ci_lower, combavg_ci_upper | intersection of the interval `sel_avg975_ci` with the interval `sim975_ci`; a lower limit above the upper limit marks an empty intersection |
| pop_lower, pop_upper | population value of the bounds of the fold maps: for every fold the means, over the evaluation sample, of the selected lower term and of the selected upper term at the exact distributions, averaged with the shares of the folds in the sample; the target of `sel_lower` and `sel_upper` |
| loss | width lost relative to the full covariates, (full_lower - pop_lower) + (pop_upper - full_upper) |
| family_fold0, family_fold1, family_fold2, family_fold3, family_fold4 | family of the selection rule of fold 0 to fold 4: `one` for one pair of terms for all persons, `clusters` for k-means clusters on the logistic first-stage model, `boost-clusters` for k-means clusters on the first-stage model with gradient-boosted trees, `classes` for the terms of every person at the latent class model, `classes-strata` for the classes of the latent class model as strata, `logistic` for the terms of every person at the logistic first-stage model |
| k_fold0, k_fold1, k_fold2, k_fold3, k_fold4 | number of strata or classes of the selection rule of fold 0 to fold 4; 1 for the family `one` and 0 for the family `logistic` |
| penalty_fold0, penalty_fold1, penalty_fold2, penalty_fold3, penalty_fold4 | penalty of the first stage of the selection rule of fold 0 to fold 4: the penalty of the logistic first-stage model for the families `clusters` and `logistic`, the penalty constant of the latent class model for the families `classes` and `classes-strata`; empty for the families `one` and `boost-clusters` |
| seconds | running time in seconds of the estimates, the intervals and the population values of the row; in the rows of the bounds per subgroup, the running time of the bounds and of the values of the subgroups |
| fit_seconds | running time in seconds of the choices and of the fits of the selection rules of all folds; one value for all rows of a replicate with the same number of folds |
| logistic_penalty_fold0, logistic_penalty_fold1, logistic_penalty_fold2, logistic_penalty_fold3, logistic_penalty_fold4 | penalty of the logistic first-stage model chosen by the predictive fit inside the fitting sample of fold 0 to fold 4: 1, 10 or 100; the same value in all rows of a replicate with the same number of folds |
| gain_fit_fold0, gain_fit_fold1, gain_fit_fold2, gain_fit_fold3, gain_fit_fold4 | gain of the selection rule of `person-classes` on the inner split of the fitting sample of fold 0 to fold 4; the same value in all rows of a replicate with the same number of folds |
| gain_fit_se_fold0, gain_fit_se_fold1, gain_fit_se_fold2, gain_fit_se_fold3, gain_fit_se_fold4 | standard error of the gain of the column `gain_fit_fold0` to `gain_fit_fold4` of the same fold |
| choice_fold0, choice_fold1 | Experiments 1 to 5, rows with two folds: family chosen for `choice` inside the fitting sample of fold 0 and of fold 1: `clusters-tuned`, `boost-clusters`, `person-classes` (the map of `person-classes-rule`) or `one` (no positive gain); the same value in all rows of a replicate with two folds |
| choice_fit_fold0, choice_fit_fold1 | Experiments 1 to 5, rows with two folds: family chosen for `choice-fit` inside the fitting sample of fold 0 and of fold 1: `clusters-tuned`, `boost-clusters`, `person-classes` (the map of `person-classes`) or `one` (no positive gain); the same value in all rows of a replicate with two folds |
| sel_pn_lower, sel_pn_upper, sel_ps_lower, sel_ps_upper | Experiments 1 to 5, rows of `clusters-tuned` and `classes-strata`: bounds on PN and on PS with the strata of the fold maps and the binding terms of every stratum selected out of fold: the terms bind at the margins of the stratum among the persons outside the fold, shrunk toward the pooled margins by the weight of 20 persons per design arm, and are evaluated among the persons of the fold; strata with fewer than 2 persons of a design arm in the fold are merged, and the bounds of the two folds are averaged; values outside [0, 1] are kept; `sel_ps_lower` and `sel_ps_upper` are empty in 1 replicate of Experiment 1, in which the free-choice arm of a fold holds no person in the conditioning cell of PS, and the interval of the replicate has the limits 0 and 1 |
| sel_pn_ci_lower, sel_pn_ci_upper, sel_ps_ci_lower, sel_ps_ci_upper | Experiments 1 to 5, rows of `clusters-tuned` and `classes-strata`: 95% interval for PN and for PS, the intersection of the Imbens-Manski intervals of the two folds, each at the level 0.975, with bootstrap standard errors (200 resamples within folds and design arms, memberships and selected terms held fixed), cut to [0, 1] |
| fit_rmse | rows with the terms of every person in all folds (`person-logistic-tuned`, `person-classes`, `person-classes-f5`, and the replicates of `person-classes-guard`, `person-classes-rule`, `choice` and `choice-fit` with the family `classes` in all folds): error of the fitted distributions, the root of the mean, over the evaluation sample, of the squared Euclidean distance between the fitted and the exact distribution of the augmented outcome, averaged over the first-stage models of the folds with the shares of the folds in the sample |
| agree_lower, agree_upper | rows with the terms of every person in all folds: share of the evaluation sample whose selected lower term and whose selected upper term is the binding term at the exact distribution, averaged over the first-stage models of the folds with the shares of the folds in the sample |
| eval_log_prob | rows with the terms of every person in all folds: predictive fit on the evaluation sample, the mean log probability of the observed cell of a person given the design arm at the fitted distribution, averaged over the first-stage models of the folds with the shares of the folds in the sample |
| labels | Experiments 1 to 5, rows of `labels-clusters`, `labels-classes` and `labels-classes-person`: number of subgroups with bounds, at most 3. The labels of the two fold encoders are aligned by the Hungarian assignment on the agreement of their memberships over all persons, a person takes the label of the largest membership under the encoder fitted without the fold of the person, and a subgroup has bounds when every fold holds two or more of its persons in every design arm |
| label_cover_truth | True when the interval of every subgroup contains the true PNS of the subgroup |
| label_cover_lower, label_cover_upper | True when the interval of every subgroup contains the lower end, and True when the interval of every subgroup contains the upper end, of the bounds of the subgroup with the full covariates |
| label_length | mean length of the intervals of the subgroups |
| label_disjoint | True when the intervals of two subgroups are disjoint |
| label_truth_range | largest minus smallest true PNS of a subgroup |
| label0_true_pns, label1_true_pns, label2_true_pns | true PNS of the subgroup: the mean of the true PNS at the covariates over the persons of the evaluation sample with the label under the encoder of a fold, the values of the two fold encoders averaged with the shares of the folds in the subgroup; the subgroups of a row are numbered by rising true PNS, and the columns of a subgroup without bounds are empty |
| label0_share, label1_share, label2_share | share of the persons of the sample in the subgroup |
| label0_lower, label1_lower, label2_lower, label0_upper, label1_upper, label2_upper | PNS bounds of the subgroup: for every fold the sums over the design arms of the mean scores among the persons of the subgroup in the fold, averaged with the shares of the folds in the subgroup; the scores belong to the terms of the stratum of the person (`labels-clusters`, `labels-classes`) or to the terms of the person at the fitted distribution (`labels-classes-person`) |
| label0_ci_lower, label1_ci_lower, label2_ci_lower, label0_ci_upper, label1_ci_upper, label2_ci_upper | interval of the subgroup: the Imbens-Manski interval at the level 1 - 0.05 / K for the K subgroups with bounds, built on the bounds of the subgroup and their standard errors, which treat the folds as independent; the intervals of a row have the joint level 0.95 by the union bound |
| label0_full_lower, label1_full_lower, label2_full_lower, label0_full_upper, label1_full_upper, label2_full_upper | bounds of the subgroup with the full covariates: the means of the lower and of the upper PNS bound at the exact distributions over the persons of the evaluation sample with the label, averaged over the two fold encoders as `label0_true_pns` |

### exp1-added-cells.csv, exp2-added-cells.csv, exp3-added-cells.csv, exp4-added-cells.csv, exp5-added-cells.csv and exp7-added-cells.csv

One row per cell and estimator of Q14 to Q17, over the replicates without failure. A column holds a mean over the replicates with a value unless the description states a number, a share or a standard error. The columns of fold 2, fold 3 and fold 4 stand in the tables of Experiments 1 and 4, and the columns for PN, PS and the subgroups stand in the tables of Experiments 1 to 5. An interval with a lower limit above the upper limit is counted with the length 0 and as an interval that contains no value.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| replicates | number of replicates without failure |
| true_pns, true_pn, true_ps | mean true PNS, PN and PS of the simulated populations |
| full_lower, full_upper | mean population PNS bounds stratified by the full covariates |
| full_pn_lower, full_pn_upper, full_ps_lower, full_ps_upper | mean population bounds on PN and PS stratified by the full covariates |
| sim_ci_lower, sim_ci_upper, sim975_ci_lower, sim975_ci_upper | mean limits of the whole-sample interval without strata at the level 0.95 and at the level 0.975 |
| eval_log_prob_exact | mean log probability of the observed cells of the evaluation sample given the design arm at the exact distributions |
| folds | number of folds of the estimator, 2 or 5 |
| sel_lower, sel_upper | mean PNS bounds of the estimator |
| sel_se_lower, sel_se_upper | mean standard errors of the two bounds |
| sel_ci_lower, sel_ci_upper | mean limits of the intersection of the fold intervals |
| sel_avg_ci_lower, sel_avg_ci_upper | mean limits of the pooled interval |
| sel975_ci_lower, sel975_ci_upper | mean limits of the intersection of the fold intervals, each at the level 1 - 0.025 / F for F folds |
| sel_avg975_ci_lower, sel_avg975_ci_upper | mean limits of the pooled interval at the level 0.975 |
| comb_ci_lower, comb_ci_upper | mean limits of the combined interval |
| combavg_ci_lower, combavg_ci_upper | mean limits of the pooled interval at the level 0.975 intersected with the whole-sample interval without strata at the level 0.975 |
| pop_lower, pop_upper | mean population value of the bounds of the fold maps |
| loss | mean width lost relative to the full covariates, (full_lower - pop_lower) + (pop_upper - full_upper) |
| k_fold0, k_fold1, k_fold2, k_fold3, k_fold4 | mean number of strata or classes of the selection rule of fold 0 to fold 4, with 1 for one pair of terms for all persons and 0 for the terms of every person at the logistic first-stage model |
| penalty_fold0, penalty_fold1, penalty_fold2, penalty_fold3, penalty_fold4 | mean penalty of the first stage of the selection rule of fold 0 to fold 4, over the replicates with a penalty |
| seconds | mean running time in seconds of the estimates, the intervals and the population values of the row |
| fit_seconds | mean running time in seconds of the choices and of the fits of the selection rules of all folds |
| logistic_penalty_fold0, logistic_penalty_fold1, logistic_penalty_fold2, logistic_penalty_fold3, logistic_penalty_fold4 | mean penalty of the logistic first-stage model chosen inside the fitting sample of fold 0 to fold 4 |
| gain_fit_fold0, gain_fit_fold1, gain_fit_fold2, gain_fit_fold3, gain_fit_fold4 | mean gain of the selection rule of `person-classes` on the inner split of the fitting sample of fold 0 to fold 4 |
| gain_fit_se_fold0, gain_fit_se_fold1, gain_fit_se_fold2, gain_fit_se_fold3, gain_fit_se_fold4 | mean standard error of the gain of fold 0 to fold 4 |
| sel_pn_lower, sel_pn_upper, sel_ps_lower, sel_ps_upper | rows of `clusters-tuned` and `classes-strata`: mean bounds on PN and on PS with binding terms selected out of fold |
| sel_pn_ci_lower, sel_pn_ci_upper, sel_ps_ci_lower, sel_ps_ci_upper | rows of `clusters-tuned` and `classes-strata`: mean limits of the 95% interval for PN and for PS |
| fit_rmse | rows with the terms of every person: mean error of the fitted distributions, the root of the mean, over the evaluation sample, of the squared Euclidean distance between the fitted and the exact distribution of the augmented outcome, over the replicates with the terms of every person in all folds |
| agree_lower, agree_upper | rows with the terms of every person: mean share of the evaluation sample whose selected lower term and whose selected upper term is the binding term at the exact distribution, over the replicates with the terms of every person in all folds |
| eval_log_prob | rows with the terms of every person: mean predictive fit on the evaluation sample, over the replicates with the terms of every person in all folds |
| labels | rows of `labels-clusters`, `labels-classes` and `labels-classes-person`: mean number of subgroups with bounds |
| label_length | mean of the mean length of the intervals of the subgroups |
| label_truth_range | mean of the largest minus the smallest true PNS of a subgroup |
| label0_true_pns, label1_true_pns, label2_true_pns | mean true PNS of the subgroup, the subgroups of a replicate numbered by rising true PNS, over the replicates with bounds of the subgroup |
| label0_share, label1_share, label2_share | mean share of the persons of the sample in the subgroup |
| label0_lower, label1_lower, label2_lower, label0_upper, label1_upper, label2_upper | mean PNS bounds of the subgroup |
| label0_ci_lower, label1_ci_lower, label2_ci_lower, label0_ci_upper, label1_ci_upper, label2_ci_upper | mean limits of the interval of the subgroup |
| label0_full_lower, label1_full_lower, label2_full_lower, label0_full_upper, label1_full_upper, label2_full_upper | mean bounds of the subgroup with the full covariates |
| pop_width | mean width of the population value of the bounds of the fold maps |
| full_width | mean width of the population PNS bounds stratified by the full covariates |
| valid_pns | share of replicates whose population value of the bounds contains the true PNS (tolerance 0.001 for the Monte Carlo error of the evaluation sample) |
| sel_width | mean width of the estimated PNS bounds |
| sel_err_lower, sel_err_upper | mean signed error of the estimated endpoints against the population value of the bounds of the fold maps |
| sel_ci_width, selavg_ci_width, comb_ci_width, combavg_ci_width, sim_ci_width | mean length of the 95% interval |
| sel_covers_truth, selavg_covers_truth, comb_covers_truth, combavg_covers_truth, sim_covers_truth | share of replicates whose interval contains the true PNS |
| sel_covers_lower_end, sel_covers_upper_end, selavg_covers_lower_end, selavg_covers_upper_end, comb_covers_lower_end, comb_covers_upper_end, combavg_covers_lower_end, combavg_covers_upper_end, sim_covers_lower_end, sim_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |
| sel_covers_lower_target, sel_covers_upper_target, selavg_covers_lower_target, selavg_covers_upper_target, comb_covers_lower_target, comb_covers_upper_target, combavg_covers_lower_target, combavg_covers_upper_target | share of replicates whose interval covers the target of the estimate at the lower end and at the upper end: the lower limit lies at or under `pop_lower`, and the upper limit lies at or over `pop_upper` |
| sel_below_half, selavg_below_half, comb_below_half, combavg_below_half, sim_below_half | share of replicates whose interval has an upper limit under 0.5 |
| sel_excludes_zero, selavg_excludes_zero, comb_excludes_zero, combavg_excludes_zero, sim_excludes_zero | share of replicates whose interval has a lower limit over 0 |
| full_upper_below_half, full_lower_above_zero | share of replicates whose identified set has an upper end under 0.5, and share of replicates whose identified set has a lower end over 0 |
| sel_pn_width, sel_ps_width | rows of `clusters-tuned` and `classes-strata`: mean width of the bounds on PN and on PS with binding terms selected out of fold |
| sel_pn_ci_width, sel_ps_ci_width | rows of `clusters-tuned` and `classes-strata`: mean length of the 95% interval for PN and for PS |
| sel_pn_covers_truth, sel_ps_covers_truth | rows of `clusters-tuned` and `classes-strata`: share of replicates whose interval contains the true PN and the true PS |
| sel_pn_covers_lower_end, sel_pn_covers_upper_end, sel_ps_covers_lower_end, sel_ps_covers_upper_end | rows of `clusters-tuned` and `classes-strata`: share of replicates whose interval contains the lower end and the upper end of the population bounds of the full covariates on PN and on PS |
| label_cover_truth | rows of `labels-clusters`, `labels-classes` and `labels-classes-person`: share of replicates in which the interval of every subgroup contains the true PNS of the subgroup |
| label_cover_lower, label_cover_upper | share of replicates in which the interval of every subgroup contains the lower end, and share in which the interval of every subgroup contains the upper end, of the bounds of the subgroup with the full covariates |
| label_disjoint | share of replicates in which the intervals of two subgroups are disjoint |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| sel_ci_width_se, selavg_ci_width_se, comb_ci_width_se, sim_ci_width_se | Monte Carlo standard error of the mean length of the 95% interval |

### q14-first-stage.csv

One row per cell and estimator, Experiments 1 to 5 and 7. The rows with the source `added` hold the estimators of Q14 to Q17 other than `labels-clusters`, `labels-classes` and `labels-classes-person`. The rows with the source `reference` hold estimators of Q1 to Q13, computed from the rows of the same replicates in `exp1-replicates.csv` to `exp5-replicates.csv` and `exp7-replicates.csv`: `plain`, `bottleneck-logistic`, `bottleneck-auto` and `unit-terms` in Experiments 1 to 3, with `reach-practice` in Experiment 2; `plain`, `bottleneck-k4`, `bottleneck-boost-k4`, `unit-terms` and `unit-terms-boost` in Experiments 4 and 5, with `bottleneck-auto` in Experiment 4 and `bottleneck-boost-auto` in Experiment 5; `plain` and `bottleneck-logistic` in Experiment 7. In the rows with the source `reference` the prefixes `sel`, `selavg`, `comb` and `sim` keep the definitions of the first table of prefixes.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| source | `added` for an estimator of Q14 to Q17, `reference` for an estimator of Q1 to Q13 |
| replicates | number of replicates without failure |
| pop_width | mean width of the population bounds of the estimator: for the source `added`, the population value of the bounds of the fold maps; for the source `reference`, the population PNS bounds of the estimator in the tables of Q1 to Q13 |
| pop_width_se | Monte Carlo standard error of `pop_width` |
| loss | mean width lost relative to the full covariates, (full_lower - pop_lower) + (pop_upper - full_upper) |
| valid_pns | share of replicates whose population bounds contain the true PNS (tolerance 0.001 for the Monte Carlo error of the evaluation sample) |
| sel_width | mean width of the estimated PNS bounds |
| sel_err_lower, sel_err_upper | mean signed error of the estimated endpoints against the population endpoints of the same estimator |
| full_width | mean width of the population PNS bounds stratified by the full covariates |
| full_upper_below_half, full_lower_above_zero | share of replicates whose identified set has an upper end under 0.5, and share of replicates whose identified set has a lower end over 0 |
| fit_rmse | rows with the terms of every person: mean error of the fitted distributions, the root of the mean, over the evaluation sample, of the squared Euclidean distance between the fitted and the exact distribution of the augmented outcome; for the source `added`, over the replicates with the terms of every person in all folds; for the source `reference`, in the rows of `unit-terms` and `unit-terms-boost` |
| eval_log_prob | source `added`, rows with the terms of every person: mean predictive fit on the evaluation sample, the mean log probability of the observed cell of a person given the design arm at the fitted distribution, over the replicates with the terms of every person in all folds |
| eval_log_prob_exact | source `added`: mean log probability of the observed cells of the evaluation sample given the design arm at the exact distributions |
| agree_lower, agree_upper | rows with the terms of every person: mean share of the evaluation sample whose selected lower term and whose selected upper term is the binding term at the exact distribution; for the source `reference`, in the rows of `unit-terms` and `unit-terms-boost` |
| fit_seconds | source `added`: mean running time in seconds of the choices and of the fits of the selection rules of all folds, one time for all estimators of a replicate with the same number of folds |
| sel_ci_width, selavg_ci_width, comb_ci_width, combavg_ci_width, sim_ci_width | mean length of the 95% interval; `combavg_ci_width` for the source `added` |
| sel_ci_width_se, selavg_ci_width_se, comb_ci_width_se, sim_ci_width_se | Monte Carlo standard error of the mean length of the 95% interval |
| sel_covers_truth, selavg_covers_truth, comb_covers_truth, combavg_covers_truth, sim_covers_truth | share of replicates whose interval contains the true PNS; `combavg_covers_truth` for the source `added` |
| sel_covers_lower_end, sel_covers_upper_end, selavg_covers_lower_end, selavg_covers_upper_end, comb_covers_lower_end, comb_covers_upper_end, combavg_covers_lower_end, combavg_covers_upper_end, sim_covers_lower_end, sim_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set, the interval of the population bounds of the full covariates; the columns of `combavg` for the source `added` |
| sel_covers_lower_end_se, sel_covers_upper_end_se, selavg_covers_lower_end_se, selavg_covers_upper_end_se, comb_covers_lower_end_se, comb_covers_upper_end_se, combavg_covers_lower_end_se, combavg_covers_upper_end_se, sim_covers_lower_end_se, sim_covers_upper_end_se | Monte Carlo standard error of the share of replicates whose interval contains the lower end and the upper end of the identified set, the root of share times (1 - share) over the number of replicates; the columns of `combavg` for the source `added` |
| sel_below_half, selavg_below_half, comb_below_half, combavg_below_half, sim_below_half | share of replicates whose interval has an upper limit under 0.5; `combavg_below_half` for the source `added` |
| sel_excludes_zero, selavg_excludes_zero, comb_excludes_zero, combavg_excludes_zero, sim_excludes_zero | share of replicates whose interval has a lower limit over 0; `combavg_excludes_zero` for the source `added` |
| sel_against_sim, selavg_against_sim, comb_against_sim | mean length of the interval `sel`, `selavg` and `comb` relative to the whole-sample interval without strata: the mean length of the row divided by `sim_ci_width` of `one-stratum` in the cell, minus 1 |

### q14-paired.csv

One row per cell, interval and pair of estimators, Experiments 1 to 5 and 7. The first estimator of every pair is the primary estimator `person-classes`. The second estimator is every other estimator of Q14 to Q17 with two folds and bounds for all persons, every estimator with the source `reference` in `q14-first-stage.csv` other than `plain`, and `whole-sample`. For `whole-sample` the length of the second interval is the length of the whole-sample 95% interval without strata, whatever the interval of the row.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| interval | prefix of the compared intervals: `sel`, `selavg` or `comb` |
| first, second | pair of estimators; `first` is `person-classes` |
| replicates | number of replicates with both intervals |
| difference, se | mean paired difference of the interval lengths, first minus second, and its standard error |
| first_shorter | share of replicates in which the first estimator has the shorter interval |

### q14-choices.csv

One row per cell, estimator, quantity and value, Experiments 1 to 5 and 7: the distribution of a choice over the fold maps of the estimator, the folds of all replicates of the cell counted. The rows cover the estimators of Q14 to Q17 other than `labels-clusters`, `labels-classes` and `labels-classes-person`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| quantity | choice described by the row: `logistic_penalty`, the penalty of the logistic first-stage model chosen by the predictive fit (rows of `clusters-tuned`); `family`, the family of the selection rule of a fold; `number`, the number of strata or classes of the selection rule of a fold; `penalty`, the penalty of the first stage of the selection rule of a fold; `choice`, the family chosen for `choice` (rows of `choice`); `choice_fit`, the family chosen for `choice-fit` (rows of `choice-fit`) |
| value | value of the quantity: 1, 10 or 100 for `logistic_penalty`; `one`, `clusters`, `boost-clusters`, `classes`, `classes-strata` or `logistic` for `family`; 0, 1, 2, 3, 4 or 6 for `number`, with 1 for one pair of terms for all persons and 0 for the terms of every person at the logistic first-stage model; 1, 10, 30 or 100 for `penalty`; `clusters-tuned`, `boost-clusters`, `person-classes` or `one` for `choice` and `choice_fit` |
| share | share of the fold maps with the value among the fold maps with a value of the quantity |
| folds | number of fold maps with a value of the quantity: the number of folds times the number of replicates for every quantity other than `penalty`; for `penalty`, the fold maps of the families `clusters`, `logistic`, `classes` and `classes-strata` |

### q14-coverage.csv

One row per estimator, interval and threshold. An entry is the coverage of one end of the identified set by the interval of the estimator in one cell of Experiments 1 to 5. The rows cover the estimators of `q14-first-stage.csv` of both sources.

| Column | Description |
|---|---|
| estimator | estimator label |
| interval | prefix of the interval: `sel`, `selavg`, `comb`, `combavg` or `sim`; `combavg` for the estimators of Q14 to Q17 |
| entries | number of entries: two ends times the number of cells with the estimator |
| threshold | coverage threshold: 0.90, 0.91, 0.92 or 0.93 |
| observed | number of entries with a coverage at or below the threshold |
| expected | number of entries expected at or below the threshold when every entry has the coverage 0.95 exactly |
| mean_coverage, lowest | mean and lowest coverage over the entries |

### q14-pn-ps.csv

One row per cell and estimator with an interval for PN and PS. The rows with the source `added` hold `clusters-tuned` and `classes-strata` in Experiments 1 to 5; the rows with the source `reference` hold `plain` and `bottleneck-logistic` in Experiments 1, 2, 3 and 7, computed from `exp1-replicates.csv`, `exp2-replicates.csv`, `exp3-replicates.csv` and `exp7-replicates.csv`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| source | `added` for an estimator of Q14 to Q17, `reference` for an estimator of Q1 to Q13 |
| replicates | number of replicates with an interval for PN |
| sel_pn_width, sel_ps_width | mean width of the bounds on PN and on PS with binding terms selected out of fold |
| sel_pn_ci_width, sel_ps_ci_width | mean length of the 95% interval for PN and for PS |
| sel_pn_covers_truth, sel_ps_covers_truth | share of replicates whose interval contains the true PN and the true PS |
| sel_pn_covers_lower_end, sel_pn_covers_upper_end, sel_ps_covers_lower_end, sel_ps_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the population bounds of the full covariates on PN and on PS |

### q15-family.csv

One row per cell and estimator, Experiments 1 to 5, for the eleven estimators of Q14 to Q17 with two folds and bounds for all persons. The table ranks the mean interval lengths of the estimators of a cell. The lengths and the coverage of `choice` and `choice-fit` stand in `q14-first-stage.csv`, and the shares of the chosen families in `q14-choices.csv`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| replicates | number of replicates without failure |
| sel_ci_width, selavg_ci_width, comb_ci_width | mean length of the 95% interval |
| sel_distance, selavg_distance, comb_distance | mean length of the interval of the row minus the shortest mean length of the same interval among the estimators of the cell in the table |
| sel_rank, selavg_rank, comb_rank | rank of the mean length of the interval among the estimators of the cell in the table, 1 for the shortest; equal lengths share the smallest rank |

### q16-subgroups.csv

One row per cell and estimator of the bounds per subgroup (`labels-clusters`, `labels-classes`, `labels-classes-person`), Experiments 1 to 5. The subgroups of a replicate are numbered by rising true PNS. A share or a mean runs over all replicates of the cell, whatever the number of subgroups with bounds, and the columns of one subgroup run over the replicates with bounds for the subgroup. A subgroup has bounds when every fold holds two or more of its persons in every design arm. The protocol states the level of an interval for three subgroups with bounds, 1 - 0.05 / 3; a replicate with bounds for K subgroups has intervals at the level 1 - 0.05 / K, the rule of `ibstrata.selection.label_bounds`, and the column `three_labels` gives the share of replicates with three.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| replicates | number of replicates without failure |
| three_labels | share of replicates with bounds for three subgroups |
| label_cover_truth | share of replicates in which the interval of every subgroup contains the true PNS of the subgroup |
| label_cover_lower, label_cover_upper | share of replicates in which the interval of every subgroup contains the lower end, and share in which the interval of every subgroup contains the upper end, of the bounds of the subgroup with the full covariates |
| label_disjoint | share of replicates in which the intervals of two subgroups are disjoint |
| label_length | mean of the mean length of the intervals of the subgroups |
| label_truth_range | mean of the largest minus the smallest true PNS of a subgroup |
| label0_true_pns, label1_true_pns, label2_true_pns | mean true PNS of the subgroup, the subgroups of a replicate numbered by rising true PNS, over the replicates with bounds of the subgroup |
| label0_share, label1_share, label2_share | mean share of the persons of the sample in the subgroup |
| label0_lower, label1_lower, label2_lower, label0_upper, label1_upper, label2_upper | mean PNS bounds of the subgroup |
| label0_ci_lower, label1_ci_lower, label2_ci_lower, label0_ci_upper, label1_ci_upper, label2_ci_upper | mean limits of the interval of the subgroup, the Imbens-Manski interval at the level 1 - 0.05 / K for the K subgroups with bounds |
| label0_full_lower, label1_full_lower, label2_full_lower, label0_full_upper, label1_full_upper, label2_full_upper | mean bounds of the subgroup with the full covariates |

### q17-folds.csv

One row per cell and estimator, for the ten cells with five folds (the eight cells of Experiment 1 with three latent profiles, decoy structure and purity 0 or 0.85, and the two cells of Experiment 4 with n of 600 and 1500) and the estimators `clusters-tuned`, `person-classes`, `clusters-tuned-f5` and `person-classes-f5`. The pooled interval of two folds in every cell of Experiments 1 to 5 and 7 stands in `q14-first-stage.csv` under the prefix `selavg`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell: experiment, purity of the response types within the latent profiles, decoy structure (True when present), sample size and number of strata of the cell (the number of latent profiles in Experiments 1 and 7, four in Experiments 2 to 5; the rows of an estimator with a number of strata of its own keep the number of the cell); purity is 0 in Experiment 3, whose compositions are given in the protocol, and -1 in Experiments 4 and 5, the experiments without the factor |
| estimator | estimator label |
| folds | number of folds of the estimator, 2 or 5 |
| replicates | number of replicates without failure |
| pop_width | mean width of the population value of the bounds of the fold maps |
| sel_width | mean width of the estimated PNS bounds |
| sel_ci_width, selavg_ci_width, comb_ci_width, combavg_ci_width | mean length of the 95% interval |
| sel_covers_truth, selavg_covers_truth, comb_covers_truth, combavg_covers_truth | share of replicates whose interval contains the true PNS |
| sel_covers_lower_end, sel_covers_upper_end, selavg_covers_lower_end, selavg_covers_upper_end, comb_covers_lower_end, comb_covers_upper_end, combavg_covers_lower_end, combavg_covers_upper_end | share of replicates whose interval contains the lower end and the upper end of the identified set |
| sel_covers_lower_target, sel_covers_upper_target, selavg_covers_lower_target, selavg_covers_upper_target, comb_covers_lower_target, comb_covers_upper_target, combavg_covers_lower_target, combavg_covers_upper_target | share of replicates whose interval covers the target of the estimate at the lower end and at the upper end: the lower limit lies at or under the population value of the lower bound of the fold maps, and the upper limit lies at or over the population value of the upper bound |
| sel_err_lower, sel_err_upper | mean signed error of the estimated endpoints against the population value of the bounds of the fold maps |
| se_ratio_lower, se_ratio_upper | mean standard error of the lower and of the upper bound divided by the standard deviation, over the replicates, of the error of the bound against the population value of the bounds of the fold maps |

### checks-replicates.csv

One row per cell, replicate and variant of the constants of the proposed estimator (Q18), six cells with 200 replicates each (section 7 of the protocol), computed by `scripts/simulation_checks.py` on the data sets, the folds and the inner splits of the study. The variant `study` repeats the constants of the study, and its rows equal the rows of `person-classes` in the replicate tables of Q14. The rows of the variant `study` also hold the single-split intervals of Q19.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell, as in the replicate tables of Q14 (purity empty in Experiments 4 and 5) |
| replicate | replicate number |
| estimator | `person-classes` |
| variant | `study`, `pseudo-0.25`, `pseudo-4`, `long-fit`, `wide-grids`, `random-start`, `inner-thirds`: the constants of section 7 of the protocol |
| error, seconds | error message of a failed variant (empty otherwise); running time of the variant in seconds |
| true_pns, full_lower, full_upper | true PNS; population PNS bounds stratified by the full covariates |
| sim_ci_lower, sim_ci_upper, sim975_ci_lower, sim975_ci_upper | whole-sample interval without strata at the levels 0.95 and 0.975 |
| folds | 2 |
| sel_lower, sel_upper, sel_se_lower, sel_se_upper | estimated PNS bounds with the terms of every person selected out of fold, and their standard errors |
| sel_ci_lower, sel_ci_upper, sel_avg_ci_lower, sel_avg_ci_upper | intersection of the two fold intervals at the level 0.975 each; pooled interval at the level 0.95 |
| sel975_ci_lower, sel975_ci_upper, sel_avg975_ci_lower, sel_avg975_ci_upper | the same at the level 0.975 (fold intervals at 0.9875 each) |
| comb_ci_lower, comb_ci_upper, combavg_ci_lower, combavg_ci_upper | combined interval: intersection of the fold intervals at 0.9875 each with the whole-sample interval at 0.975; the same with the pooled interval |
| pop_lower, pop_upper, loss | population value of the bounds of the fold maps on the evaluation sample, averaged with the shares of the folds; width lost relative to the full covariates |
| fit_rmse, agree_lower, agree_upper, eval_log_prob | error of the fitted distributions, shares of the evaluation sample whose selected terms are the binding terms, and mean log probability of the observed cells, as in the replicate tables of Q14 |
| family_fold0, k_fold0, penalty_fold0, family_fold1, k_fold1, penalty_fold1 | family (`classes`), number of classes and penalty of the map of every fold |
| fit_seconds, k_chosen, penalty_chosen | running time of the choices and fits of both folds; mean over the two folds of the chosen number of classes and of the chosen penalty |
| single_lower, single_upper, single_ci_lower, single_ci_upper | variant `study`: estimate of fold 0 alone with the map fitted on fold 1, and its interval at the level 0.95 (Q19) |
| single975_ci_lower, single975_ci_upper, singlecomb_ci_lower, singlecomb_ci_upper | variant `study`: the interval of fold 0 at the level 0.975 and its intersection with the whole-sample interval at the level 0.975 |

### q18-constants.csv

One row per cell and variant (`scripts/summarize_checks.py`), means over the replicates without error.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell |
| variant | variant of the constants |
| replicates | number of replicates without error |
| pop_width, valid_pns | mean width of the population value of the bounds of the fold maps; share of replicates whose population bounds contain the true PNS (tolerance 0.001) |
| sel_ci_width, sel_covers_truth, sel_covers_lower_end, sel_covers_upper_end | mean length of the intersection of the fold intervals and its coverage of the true PNS, of the lower end and of the upper end of the identified set |
| comb_ci_width, comb_covers_truth, comb_covers_lower_end, comb_covers_upper_end | the same for the combined interval |
| k_chosen, penalty_chosen | mean chosen number of classes and mean chosen penalty |
| fit_rmse, agree_lower, agree_upper, fit_seconds | means of the columns of the same names of `checks-replicates.csv` |
| comb_ci_width_se | Monte Carlo standard error of `comb_ci_width` |
| comb_diff_vs_study, comb_diff_vs_study_se | mean paired difference of the length of the combined interval against the variant `study` in the same replicates, and its standard error |

### q19-single-split.csv

One row per cell (`scripts/summarize_checks.py`), from the rows of the variant `study`.

| Column | Description |
|---|---|
| experiment, purity, decoy, n, k | cell |
| replicates | number of replicates without error |
| single_ci_width, single_covers_truth, single_covers_lower_end, single_covers_upper_end | mean length and coverage (true PNS, lower end, upper end of the identified set) of the interval of fold 0 alone at the level 0.95 |
| singlecomb_ci_width, singlecomb_covers_truth, singlecomb_covers_lower_end, singlecomb_covers_upper_end | the same for the intersection of the interval of fold 0 at the level 0.975 with the whole-sample interval at the level 0.975 |
| sel_ci_width, sel_covers_truth, sel_covers_lower_end, sel_covers_upper_end | the same for the intersection of the two fold intervals at the level 0.975 each |
| comb_ci_width, comb_covers_truth, comb_covers_lower_end, comb_covers_upper_end | the same for the combined interval |
| single_ci_width_se, singlecomb_ci_width_se, sel_ci_width_se, comb_ci_width_se | Monte Carlo standard errors of the mean lengths |

### Tables of Q20 to Q29

`review-replicates.csv` holds the replicates for Q20 to Q25. Q26 summarizes the Q14 replicates. The two tables `design-replicates.csv` and `design-dualbounds-replicates.csv` give the ibstrata estimates by estimator and the dual bounds by sample, respectively. In Experiment 11, `gamma` and `lam` identify selection on gains and on levels.

| Table | Measures |
|---|---|
| `q20-recalibrated.csv` | Length and coverage under both calibrations, with paired differences in length |
| `q21-point-identification.csv` | Length and coverage by estimator and interval in Experiment 10, with `always` giving the width of the identified set |
| `q22-forced-arms.csv` | Widths, lengths, coverage and the share of the forced-term interval length removed by adding terms involving choice |
| `q22-reproduction.csv` | Numbers of rows compared and largest absolute differences from Q14 |
| `q23-single-split-subgroups.csv` | Simultaneous coverage, mean length and frequency of disjoint subgroup intervals |
| `q24-selection-loss.csv` | Share of units with zero loss, mean excess width and agreement with the first binding term at each end |
| `q25-horvitz-thompson.csv` | Errors, standard errors and coverage for the Hájek and Horvitz-Thompson forms in Experiment 9 |
| `q26-coverage-detail.csv` | Coverage of both ends together and of points one quarter, one half and three quarters of the way across the identified set |
| `q27-free-choice-population.csv` | Mean widths and gains per cell, with `gain_lower` and `gain_upper` giving the gains at the two ends with the full covariates |
| `q27-replicate-gains.csv` | Distribution of gains across replicates by experiment |
| `q28-two-arm.csv` | Length, coverage, population width, differences in length and the criteria for a contribution from choice |
| `q29-dualbounds.csv` | Dual bounds and matched intervals with and without clipping to [0, 1], including counts of failed fits |

For Q28, `rule_population` marks a reduction of at least 0.02 in population width with the full covariates. The indicator `rule_length` marks a mean combined interval shorter for three arms than for two by more than two standard errors. The indicator `rule_both` marks cells meeting both criteria.

## Application

The application bounds the share of respondents whom an account of abortion care moves from the answer No to the answer Yes on legal access to abortion (persuasion, the PNS of the account for the answer Yes) and the share whom the account moves from the answer Yes to the answer No (backlash, the PNS of the account for the answer No). The application adds bounds for learned subgroups, bounds on PN and PS and two checks of the design assumptions. `application/PROTOCOL.md` states the original questions (A1 to A5), the additional checks (A6 to A11), the variables, the estimators, the random numbers, the outputs and the limitations.

The source data are the replication data of Testa, Schenk and Essel (2025), *Replication Data for: The Personal Is Political: Assessing the Effects of Personal Narratives on Public Opinion*, Harvard Dataverse, version 1.0, https://doi.org/10.7910/DVN/3BSS5C, released by the authors of the data under CC0 1.0. The [source article](https://doi.org/10.1177/1532673X251367376) describes the survey experiment. `download.py` fetches the files of the Dataverse record, and `extract.R` writes the analysis file `application/data/analysis.csv` from the raw file `01_data/01_raw/abortion_raw.rda` of `apr_dataverse.zip`. The analysis file holds no panel identifier and no text answer.

Every respondent of the survey experiment is assigned at random to forced exposure or to choice, with the probability 1/2 each. Under forced exposure the respondent is assigned to the control condition without an account, to the general argument or to the personal narrative, with the probability 1/3 each. Under choice the respondent receives the offer of the general argument or of the personal narrative, with the probability 1/2 each, reads the account after the answer Yes to the offer and proceeds without an account after the answer No. The treatment x is the display of the page with the account.

The application has two analyses, each with three design arms and the design probabilities 2/7, 2/7 and 3/7: the forced x' arm is the forced control condition, the forced x arm is the forced condition with the account, and the free-choice arm is the choice condition with the offer of the account. The analysis `personal`, the primary analysis, takes the personal narrative, and the analysis `general` takes the general argument; the forced control condition serves both analyses. The outcomes are six items on legal access to abortion asked after the treatment stage, with item 6 as the primary outcome, and every analysis runs for every item. The direction `persuasion` takes the answer Yes as the outcome y, and the direction `backlash` takes the answer No. A respondent without an answer to an item is left out of the analysis of the item, and the one respondent without an answer to the offer of the personal narrative is left out of the analysis `personal`.

The covariates are the 26 columns of `analysis.csv` from `age` to `influence_politicians`, all asked before the treatment stage. `application.py` replaces a missing value of a covariate by the median of the covariate over all 1,565 respondents.

For A1 and A2 the estimators are `no-covariates`, the Tian-Pearl bounds at the proportions of the three arms with the whole-sample interval, and four estimators of Q14 with two folds within the design arms: `one-stratum`, `clusters-tuned`, `person-logistic-tuned` and the primary estimator `person-classes`. The application takes the candidates and the constants of the simulation study, and `application.py` imports the functions for the choices inside the fitting sample from `scripts/simulation_added.py`. The reported estimates use the two folds of the fold seed 0. The four estimators with folds are repeated with the fold seeds 1 to 200, and `splits.csv` summarizes every limit over the 201 splits. The subgroups and the bounds on PN and PS are computed with the fold seed 0 for the direction `persuasion`. The master seed of the application is 20261129.

### application/data/analysis.csv

One row per respondent in the order of the raw file: 1,565 rows and 37 columns. An empty field marks a missing value. The columns from `age` to `influence_politicians` are the 26 covariates, before the replacement of missing values by medians.

| Column | Description |
|---|---|
| row | row number of the respondent in the raw file, from 1 |
| forced | 1 for a respondent assigned to forced exposure, 0 for a respondent assigned to choice |
| forced_condition | condition of a respondent assigned to forced exposure: `control` for no account, `general` for the general argument, `personal` for the personal narrative; empty for a respondent assigned to choice |
| offer | account offered to a respondent assigned to choice: `general` for the general argument, `personal` for the personal narrative; empty for a respondent assigned to forced exposure |
| accepted | answer of a respondent assigned to choice to the offer: 1 for Yes, the respondent reads the account, and 0 for No; empty for a respondent assigned to forced exposure and for the one respondent without an answer to the offer |
| age | age in years; an entry above 1000 in the raw file is read as a year of birth and replaced by 2023 minus the entry |
| woman, man | 1 for a respondent with the gender answer woman (`woman`) and with the gender answer man (`man`), 0 for every other answer |
| white, black, hispanic, asian | 1 for a respondent who ticked the category of the question on race and ethnicity (White; Black or African American; Hispanic or Latino; Asian), 0 otherwise |
| education | education, 1 to 6 |
| income | family income, 1 to 12; empty for the answer "Prefer not to say" |
| income_refused | 1 for the answer "Prefer not to say" to the question on family income, 0 otherwise |
| ideology | ideology, 1 to 7 |
| party | party identification on seven points from 1, strong Democrat, to 7, strong Republican, built from the four party questions of the raw file |
| legal_pre_1, legal_pre_2, legal_pre_3, legal_pre_4, legal_pre_5, legal_pre_6 | the six items on legal access to abortion asked before the treatment stage, in the order of the outcome items: 0 for No, 1 for Yes |
| knowledge | knowledge of the issue, 1 to 5 |
| importance | importance of the issue, 1 to 5 |
| influence_personal, influence_friends_family, influence_news, influence_social, influence_religion, influence_politicians | ratings of six influences on the opinion (personal experience, friends and family, news media, social media, religion, politicians), 0 to 4 |
| legal_post_1, legal_post_2, legal_post_3, legal_post_4, legal_post_5, legal_post_6 | the six outcome items asked after the treatment stage, "By law, do you think women should have access to abortion if she ...": (1) has already been pregnant for six weeks; (2) has already been pregnant for more than one trimester; (3) was not using birth control; (4) has a partner who disagrees with her decision; (5) has already had an abortion before; (6) wants an abortion for any reason; 0 for No, 1 for Yes |

### application/results/analysis-sets.csv

One row per analysis and item, with the numbers of respondents of the analysis of the item: 12 rows.

| Column | Description |
|---|---|
| analysis | analysis: `personal` for the personal narrative, `general` for the general argument |
| item | outcome item, 1 to 6 |
| n | number of respondents of the analysis of the item |
| forced_control, forced_account, choice | number of respondents in the forced x' arm (forced control condition), in the forced x arm (forced condition with the account) and in the free-choice arm (choice condition with the offer of the account) |
| accepted | number of respondents of the free-choice arm with the answer Yes to the offer |
| yes_share | share of the answer Yes to the item among the respondents of the analysis of the item |

### application/results/balance.csv

One row per analysis and covariate: 52 rows. The table compares the three arms of an analysis over all respondents of the arms, the one respondent without an answer to the offer of the personal narrative left out, with a missing value of a covariate replaced by the median. A standardized difference is 0 when both variances are 0.

| Column | Description |
|---|---|
| analysis | analysis: `personal` for the personal narrative, `general` for the general argument |
| covariate | name of the covariate, a column of `analysis.csv` |
| mean_control, mean_forced, mean_choice | mean of the covariate in the forced x' arm, in the forced x arm and in the free-choice arm |
| forced_vs_control | standardized difference between the forced x arm and the forced x' arm: the mean of the forced x arm minus the mean of the forced x' arm, divided by the root of the mean of the two variances |
| choice_vs_control | standardized difference between the free-choice arm and the forced x' arm, the mean of the free-choice arm minus the mean of the forced x' arm in the same form |
| choice_vs_forced | standardized difference between the free-choice arm and the forced x arm, the mean of the free-choice arm minus the mean of the forced x arm in the same form |

### application/results/compatibility.csv

One row per analysis, item, treatment and answer: 48 rows. Under the assumptions of the method the probability of an answer in a forced-treatment arm is at least the joint probability, in the free-choice arm, of the treatment of the forced-treatment arm and the answer.

| Column | Description |
|---|---|
| analysis | analysis: `personal` for the personal narrative, `general` for the general argument |
| item | outcome item, 1 to 6 |
| treatment | treatment of the row: 1 for the account, with the forced x arm, and 0 for no account, with the forced x' arm |
| answer | answer of the row: 1 for Yes, 0 for No |
| forced_margin | share of the answer among the respondents of the forced-treatment arm of the treatment |
| choice_joint | share of the respondents of the free-choice arm with the treatment and the answer |
| difference | `forced_margin` minus `choice_joint`; at least 0 in the population under the assumptions |
| se | standard error of the difference, from the normal approximation of the two shares |
| upper_limit | one-sided 95% upper confidence limit of the difference, `difference` plus 1.645 times `se`; an upper limit under 0 contradicts the assumptions |

### application/results/bounds.csv

One row per analysis, item, direction and estimator: 120 rows, five estimators for each of the 24 combinations of analysis, item and direction.

| Column | Description |
|---|---|
| analysis | analysis: `personal` for the personal narrative, `general` for the general argument |
| item | outcome item, 1 to 6 |
| direction | `persuasion` for the outcome Yes, `backlash` for the outcome No |
| split | fold seed of the row, 0 |
| n | number of respondents of the analysis of the item |
| estimator | estimator label: `no-covariates`, `one-stratum`, `clusters-tuned`, `person-logistic-tuned` or `person-classes` |
| lower, upper | PNS bounds: in the row of `no-covariates`, the Tian-Pearl bounds at the proportions of the three arms; in every other row, sums over the design arms of the mean scores of the selected terms over all respondents, adjusted by the fitted means of the scores, with values outside [0, 1] kept |
| whole_ci_lower, whole_ci_upper | row of `no-covariates`: whole-sample 95% interval, with a simultaneous critical value for the terms of a bound (4,000 normal draws with the estimated correlation of the terms) |
| se_lower, se_upper | rows of the estimators with folds: standard errors of `lower` and `upper` in closed form, with the folds treated as independent |
| fold_ci_lower, fold_ci_upper | rows of the estimators with folds: 95% interval, the intersection of the Imbens-Manski intervals of the two folds, each at the level 0.975; a lower limit above the upper limit marks an empty intersection |
| pooled_ci_lower, pooled_ci_upper | rows of the estimators with folds: pooled interval, the Imbens-Manski 95% interval built on `lower`, `upper` and their standard errors |
| comb_ci_lower, comb_ci_upper | rows of the estimators with folds: combined 95% interval, the intersection of the Imbens-Manski intervals of the two folds, each at the level 0.9875, with the whole-sample interval without covariates at the level 0.975; a lower limit above the upper limit marks an empty intersection |
| family_fold0, family_fold1 | rows of the estimators with folds: family of the selection rule of fold 0 and of fold 1: `one` for one pair of terms for all respondents, `clusters` for k-means clusters on the logistic first-stage model, `logistic` for the terms of every respondent at the logistic first-stage model, `classes` for the terms of every respondent at the latent class model |
| k_fold0, k_fold1 | rows of the estimators with folds: number of strata or classes of the selection rule of fold 0 and of fold 1; 1 for the family `one` and 0 for the family `logistic` |
| penalty_fold0, penalty_fold1 | rows of the estimators with folds: penalty of the first stage of the selection rule of fold 0 and of fold 1: the penalty of the logistic first-stage model for the families `clusters` and `logistic`, the penalty constant of the latent class model for the family `classes`; empty for the family `one` |

### application/results/splits.csv

One row per analysis, item, direction and estimator with folds (`one-stratum`, `clusters-tuned`, `person-logistic-tuned`, `person-classes`): 96 rows. A column summarizes one limit of `bounds.csv` over the 201 splits, the fold seeds 0 to 200. Every split has its own folds, inner splits and choices; the whole-sample interval inside the combined interval is the same in all splits.

| Column | Description |
|---|---|
| analysis | analysis: `personal` for the personal narrative, `general` for the general argument |
| item | outcome item, 1 to 6 |
| direction | `persuasion` for the outcome Yes, `backlash` for the outcome No |
| estimator | estimator label |
| splits | number of splits, 201 |
| lower_median, upper_median, fold_ci_lower_median, fold_ci_upper_median, pooled_ci_lower_median, pooled_ci_upper_median, comb_ci_lower_median, comb_ci_upper_median | median over the splits of the limit named before `_median`: the bounds `lower` and `upper`, the limits of the intersection of the fold intervals, of the pooled interval and of the combined interval |
| lower_p05, upper_p05, fold_ci_lower_p05, fold_ci_upper_p05, pooled_ci_lower_p05, pooled_ci_upper_p05, comb_ci_lower_p05, comb_ci_upper_p05 | 5th percentile over the splits of the limit named before `_p05` |
| lower_p95, upper_p95, fold_ci_lower_p95, fold_ci_upper_p95, pooled_ci_lower_p95, pooled_ci_upper_p95, comb_ci_lower_p95, comb_ci_upper_p95 | 95th percentile over the splits of the limit named before `_p95` |

### application/results/subgroups.csv

One row per analysis, item, rule and subgroup with bounds, for the direction `persuasion` and the fold seed 0: 63 rows. The labels of the two fold encoders are aligned by the Hungarian assignment on the agreement of their memberships over all respondents. A subgroup has bounds when every fold holds two or more of its respondents in every design arm.

| Column | Description |
|---|---|
| analysis | analysis: `personal` for the personal narrative, `general` for the general argument |
| item | outcome item, 1 to 6 |
| direction | `persuasion` in every row |
| split | fold seed of the row, 0 |
| n | number of respondents of the analysis of the item |
| lower, upper | PNS bounds of the subgroup: for every fold the sums over the design arms of the mean scores among the respondents of the subgroup in the fold, averaged with the shares of the folds in the subgroup |
| se_lower, se_upper | standard errors of `lower` and `upper`, with the folds treated as independent |
| rule | rule of the subgroups: `classes` for the three classes of the latent class model with three classes and its chosen penalty constant, every respondent in the class with the largest class probability, with the terms of every respondent at the fitted distribution of the model (the estimator `labels-classes-person`); `clusters` for three k-means clusters of the fitted distributions of the logistic first-stage model with the chosen penalty, with one pair of terms per cluster (the estimator `labels-clusters`) |
| label | label of the subgroup: 0, 1 or 2 |
| share | share of the respondents of the analysis of the item in the subgroup |
| members | number of respondents in the subgroup |
| ci_lower, ci_upper | interval of the subgroup: the Imbens-Manski interval at the level 1 - 0.05 / K for the K subgroups with bounds of the analysis, the item and the rule; the intervals of the K subgroups have the joint level 0.95 by the union bound |

### application/results/subgroup-profiles.csv

One row per row of `subgroups.csv`: 63 rows, with the means of the covariates among the respondents of the subgroup. A missing value of a covariate is replaced by the median before the mean is taken.

| Column | Description |
|---|---|
| analysis | analysis: `personal` for the personal narrative, `general` for the general argument |
| item | outcome item, 1 to 6 |
| direction | `persuasion` in every row |
| split | fold seed of the row, 0 |
| n | number of respondents of the analysis of the item |
| rule | rule of the subgroups: `classes` or `clusters`, as in `subgroups.csv` |
| label | label of the subgroup: 0, 1 or 2 |
| members | number of respondents in the subgroup |
| age, woman, man, white, black, hispanic, asian, education, income, income_refused, ideology, party, legal_pre_1, legal_pre_2, legal_pre_3, legal_pre_4, legal_pre_5, legal_pre_6, knowledge, importance, influence_personal, influence_friends_family, influence_news, influence_social, influence_religion, influence_politicians | mean, among the respondents of the subgroup, of the covariate with the same name in `analysis.csv` |

### application/results/pn-ps.csv

One row per analysis, item, quantity and estimator, for the direction `persuasion` and the fold seed 0: 48 rows.

| Column | Description |
|---|---|
| analysis | analysis: `personal` for the personal narrative, `general` for the general argument |
| item | outcome item, 1 to 6 |
| direction | `persuasion` in every row |
| split | fold seed of the row, 0 |
| n | number of respondents of the analysis of the item |
| estimator | `no-covariates` for one stratum, `classes-strata` for the classes of the latent class model of `person-classes` as strata, every respondent in the class with the largest class probability |
| lower, upper | bounds on the quantity with the binding terms of every stratum selected out of fold: the terms bind at the margins of the stratum among the respondents outside the fold, shrunk toward the pooled margins by the weight of 20 respondents per design arm, and are evaluated among the respondents of the fold; strata with fewer than 2 respondents of a design arm in the fold are merged, and the bounds of the two folds are averaged; values outside [0, 1] are kept |
| fold_ci_lower, fold_ci_upper | 95% interval for the quantity: the intersection of the Imbens-Manski intervals of the two folds, each at the level 0.975, with bootstrap standard errors (200 resamples within folds and design arms, memberships and selected terms held fixed), cut to [0, 1] |
| quantity | `pn` for the probability of necessity, the share of the respondents who chose the account and answered Yes for whom the account was necessary for the answer Yes; `ps` for the probability of sufficiency, the share of the respondents who declined the account and answered No for whom the account would have produced the answer Yes |
| plug_lower, plug_upper | Tian-Pearl bounds on the quantity at the proportions of the three arms without covariates, cut to [0, 1]; the same values in the two rows of a quantity |

### application/results/answer-strata.csv

Additional check A6 (section 8 of `application/PROTOCOL.md`, `application/scripts/answer_strata.py`): the estimator `answer-strata`, two strata by the answer to the same question before the treatment stage (the covariate `legal_pre_<item>`, 1 for Yes), with the terms of a stratum selected out of fold and the intervals of section 4 of the protocol. `answer-strata.csv` holds one row per analysis, item and direction for the fold seed 0, with the columns of `bounds.csv` (`lower` to `comb_ci_upper`) and two further columns: 24 rows.

| Column | Description |
|---|---|
| analysis, item, direction, split, n, estimator | as in `bounds.csv`; the estimator is `answer-strata` |
| lower, upper, se_lower, se_upper, whole_ci_lower, whole_ci_upper, fold_ci_lower, fold_ci_upper, pooled_ci_lower, pooled_ci_upper, comb_ci_lower, comb_ci_upper | as in `bounds.csv` |
| share_no, share_yes | shares of the respondents of the analysis set in the stratum with the earlier answer No and in the stratum with the earlier answer Yes |

### application/results/answer-strata-splits.csv

Additional check A6 (section 8 of `application/PROTOCOL.md`, `application/scripts/answer_strata.py`): the limits of the estimator `answer-strata` summarized over the fold seeds 0 to 200, one row per analysis, item and direction with the columns of `splits.csv`: 24 rows.

| Column | Description |
|---|---|
| analysis | analysis: `personal` for the personal narrative, `general` for the general argument |
| item | outcome item, 1 to 6 |
| direction | `persuasion` for the outcome Yes, `backlash` for the outcome No |
| estimator | `answer-strata` |
| splits | number of splits, 201 |
| lower_median, upper_median, fold_ci_lower_median, fold_ci_upper_median, pooled_ci_lower_median, pooled_ci_upper_median, comb_ci_lower_median, comb_ci_upper_median | median over the splits of the limit named before `_median`: the bounds `lower` and `upper`, the limits of the intersection of the fold intervals, of the pooled interval and of the combined interval |
| lower_p05, upper_p05, fold_ci_lower_p05, fold_ci_upper_p05, pooled_ci_lower_p05, pooled_ci_upper_p05, comb_ci_lower_p05, comb_ci_upper_p05 | 5th percentile over the splits of the limit named before `_p05` |
| lower_p95, upper_p95, fold_ci_lower_p95, fold_ci_upper_p95, pooled_ci_lower_p95, pooled_ci_upper_p95, comb_ci_lower_p95, comb_ci_upper_p95 | 95th percentile over the splits of the limit named before `_p95` |

### Application tables for A7 to A11

| File in `application/results/` | Content |
|---|---|
| `review-bounds.csv` | A7 to A9 at fold seed 0, including `person-classes-forced` for the forced terms at the same fit and `person-classes-fold-imputation` for training sample medians |
| `review-splits.csv` | A7 limits for `person-classes` over 201 splits |
| `design-answer-strata.csv` | A10 at fold seed 0, with `answer-strata` for all Tian-Pearl terms and `answer-strata-forced` for the forced terms |
| `design-answer-strata-splits.csv` | A10 limits for both sets of terms over 201 splits |
| `design-dualbounds.csv` | A11 estimates, standard errors and unclipped limits (`ci_lower`, `ci_upper`) for `dualbounds-forced` |

The columns `comb_ci_*` and `comb9875_ci_*` distinguish whole-sample levels of 0.975 and 0.9875 per side in the combined interval. The split summaries give the median and the 5th and 95th percentiles of each limit.

## Running the study

Protocol version 5 uses Python 3.12.10 (Windows, CPython), NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, scikit-learn 1.9.1 and the bundled ibstrata 0.11.0. The earlier runs used ibstrata 0.5.0 for Q1 to Q13, 0.6.0 for Q14 to Q17 and A1 to A5, 0.6.1 for Q18 and Q19, and 0.7.0 for Q20 to Q26 and A7 to A9. The three-arm estimators in 0.11.0 match the estimators in 0.7.0.

### Simulation

Run the commands from the archive root in a copy of the archive to preserve the original tables. The activation commands use Windows PowerShell. On Linux and macOS, use `source .venv/bin/activate` and `source .venv-comparator/bin/activate` for the respective environments.

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install numpy==2.5.5 scipy==1.18.1 pandas==3.1.1 scikit-learn==1.9.1
pip install ./ibstrata-0.11.0
python scripts/simulation.py --experiment all --workers 8
python scripts/simulation_more.py --experiment all --workers 8
python scripts/summarize.py
python scripts/simulation_added.py --experiment all --workers 8
python scripts/summarize_added.py
python scripts/simulation_checks.py --workers 14
python scripts/summarize_checks.py
python scripts/simulation_review.py --experiment all --workers 14
python scripts/summarize_review.py
python scripts/simulation_design.py --experiment all --workers 14
```

`summarize_review.py` reads the `added-*.csv`, `exp9-*.csv` and `review-*.csv` files in `results/parts/` from the preceding runs. The archive includes the result tables. The simulation scripts generate the parts and resume interrupted runs at the missing cells.

### Comparator and design summaries

Both scripts named `design_dualbounds.py` use the separate environment specified in `comparator/requirements.txt` and the bundled ibstrata package. The simulation script computes the dual bounds for Q29. The application script uses the supplied analysis file for A11.

```
deactivate
python -m venv .venv-comparator
.\.venv-comparator\Scripts\Activate.ps1
pip install -r comparator/requirements.txt ./ibstrata-0.11.0
python scripts/design_dualbounds.py --experiment all --workers 14
python application/scripts/design_dualbounds.py application/data/analysis.csv
deactivate
.\.venv\Scripts\Activate.ps1
python scripts/summarize_design.py
```

`summarize_design.py` reads `design-*.csv` and `dualbounds-*.csv` in `results/parts/` plus the three-arm results of Q20 and Q22 for Experiments 1 to 5 in `results/tables/review-replicates.csv`. The script writes the replicate tables and summaries for Q27 to Q29.

### Options for Q1 to Q17

The simulation scripts for Q1 to Q17 write every finished cell to `results/parts/`, `simulation_added.py` under the file name `added-<tag>.csv`, and continue an interrupted run with the missing cells. A run with a failed fit records the message in `error` and adds the column `traceback`. In `simulation.py` and `simulation_more.py` a failure in the intervals for PN and PS, in the sums of arm means or in the sensitivity settings adds the column `added_error`; in `simulation_added.py` a failure in the intervals for PN and PS adds the column `ratio_error`. The stored tables hold none of the three columns. `summarize.py` reads the replicate tables of Q1 to Q13 and writes the cell tables and the tables of Q1 to Q13; the results folder is an optional argument. `summarize_added.py` reads the replicate tables of Q14 to Q17 and, for the estimators with the source `reference`, the replicate tables of Q1 to Q13, and writes the cell tables and the tables of Q14 to Q17; the results folder and the folder of the replicate tables of Q14 to Q17 are optional arguments.

The archive stores `exp1-replicates.csv` and `exp1-added-replicates.csv` in compressed form, with the ending `.csv.gz`. `summarize.py`, `summarize_added.py` and `compare_rows.py` read a replicate table in plain or in compressed form, and the two summary scripts take the plain file when both forms stand in the folder. A rerun of a simulation script writes the plain file beside the compressed table.

The options below apply to `simulation.py`, `simulation_more.py` and `simulation_added.py`.

| Option | Default | Effect |
|---|---|---|
| `--experiment` | `all` | experiment to run: `1`, `2`, `3` or `all` in `simulation.py`; `4`, `5`, `6`, `7`, `8`, `9` or `all` in `simulation_more.py`; `1`, `2`, `3`, `4`, `5`, `7` or `all` in `simulation_added.py` |
| `--workers` | 8 | number of worker processes |
| `--cell` | empty | tag of one cell, for one cell per task of a job array: the script runs the cell and writes the part of the cell; a later run without `--cell` joins the parts into the replicate table of the experiment |
| `--list` | | prints the tags of all cells of the script and stops: 58 tags in `simulation.py` (for example `exp1-p85-d1-n300-k3`), 31 tags in `simulation_more.py` (for example `exp4-n600`, `exp6-rare-a0-n1500`, `exp8-pop1`) and 73 tags in `simulation_added.py`, the tags of the cells of Experiments 1 to 5 and 7 in the two other scripts |
| `--seed` | 20261117 | master seed; the default is the seed of the study |
| `--limit` | 0 | number of replicates per cell for a short trial; 0 stands for the number of the study, 200 replicates and 1,000 in Experiment 7 |
| `--only` | empty | comma-separated parts of cell tags; the script skips every other cell |
| `--out` | `results/` beside `scripts/` | results folder, with the tables in `tables/` and the parts in `parts/` |

`compare_rows.py` compares the replicate tables of two runs: `python scripts/compare_rows.py <results folder> <reference folder>` matches the rows of every replicate table of the reference folder by cell, replicate and estimator and prints the largest absolute difference over the columns of the reference table other than `seconds`, `error` and `traceback`, with the columns that differ. The script matches on the columns `experiment`, `purity`, `decoy`, `n`, `k`, `replicate` and `estimator`. The replicate tables of Experiments 1 to 5 and 7 have the seven key columns, the tables of Q14 to Q17 included, so a reference folder holds copies of tables of Experiments 1 to 5 and 7. The comparison reads numbers, so a difference in a column with text values, for example `family_fold0`, stays outside the printed differences.

`simulation_more.py`, `simulation_added.py` and `application.py` limit the numerical libraries to one thread per worker process: the top of each script sets each of the environment variables `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 unless the environment already defines the variable. `simulation.py` leaves the number of threads to the libraries, and with the library defaults the rows of version 2.0.0 repeat exactly on the machine of the runs. With the other thread setting the rows agree with the stored rows up to differences of the order of 1e-14: at most 4.1e-15 in a cell of Experiment 4 and at most 9.99e-15 in four cells of Experiments 1 to 3. The quantities computed again by `simulation_added.py` from the data sets of Q1 to Q13 agree with the stored rows up to 2e-14 in all 21,000 replicates. The fits of the logistic first-stage model end in an iterative optimizer, so rows of the estimators built on the logistic first-stage model can differ in late digits between platforms.

### Application

The application estimators use the supplied `application/data/analysis.csv`. The following optional commands rebuild the file from the source data. For A11 with a rebuilt file, run the application command in the comparator environment after extraction. The extraction script uses base R.

```
python application/scripts/download.py
Rscript application/scripts/extract.R application/raw/abortion_raw.rda application/data/analysis.csv
```

Run A1 to A10 in the main environment. The comparator commands above cover A11.

```
python application/scripts/application.py application/data/analysis.csv --workers 8
python application/scripts/answer_strata.py application/data/analysis.csv --workers 8 --splits 200
python application/scripts/review.py application/data/analysis.csv --workers 14
python application/scripts/design_check.py application/data/analysis.csv --workers 8 --splits 200
```

`download.py` needs the Python standard library only. The script fetches the files of the latest version of the Dataverse record into `application/raw/`, checks every file against the MD5 checksum of the repository, unpacks `abortion_raw.rda` from `apr_dataverse.zip` and writes `MANIFEST.sha256` with SHA-256 checksums; another target folder is an optional argument. The run used version 1.0 of the record, and the files of the run have the SHA-256 checksums `286b7d1e7d502c341075caaae0323da4807e60d6bad6cde8995761101780d73b` (`apr_dataverse.zip`, 6,318,087 bytes) and `effc268ffc5917842d3e31196f97aea3cd6e3c73f1a0a4dc0508bb6d107dc8a2` (`abortion_raw.rda`, 152,496 bytes). `extract.R` takes the path of the raw file and the path of the analysis file and replaces the stored analysis file. `application.py` takes the path of the analysis file, imports `simulation.py`, `simulation_more.py` and `simulation_added.py` from `scripts/` and writes the eight tables of A1 to A5, replacing the stored tables. The following options apply to `application.py`.

| Option | Default | Effect |
|---|---|---|
| `--workers` | 8 | number of worker processes |
| `--splits` | 200 | number of further fold seeds, from 1 to the number, for `splits.csv` |
| `--out` | `application/results/` | folder for the eight tables of A1 to A5 |

On the machine of the runs, a laptop with an AMD Ryzen 9 6900HS processor (8 cores), Experiments 1 to 3 took about 16.7 hours, Experiments 4 to 9 about 8.6 hours, the estimators of Q14 to Q17 about 4.9 hours and the original application (A1 to A5) about half an hour, each with 14 worker processes. The tests of ibstrata, which include the comparison of the bound functionals with the exact linear program, run with `pip install "./ibstrata-0.11.0[test]"` and `pytest ibstrata-0.11.0/tests`.

## License

The scripts of the simulation study and of the application are licensed under the GNU General Public License, version 3 or later (`LICENSE`), as is ibstrata 0.11.0 (`ibstrata-0.11.0/LICENSE`). The two protocols, the README and the result tables are licensed under the Creative Commons Attribution 4.0 International license (`LICENSE-DATA`). The analysis file `application/data/analysis.csv` holds columns of the replication data of Testa, Schenk and Essel (2025), which the authors of the data released under CC0 1.0. The analysis file stays under CC0 1.0.
