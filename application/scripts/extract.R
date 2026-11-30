# Analysis file of the application, written from the raw file of the replication archive
# (Testa, Schenk and Essel 2025, https://doi.org/10.7910/DVN/3BSS5C).
#
# Usage: Rscript extract.R <path to 01_data/01_raw/abortion_raw.rda> <output csv>
#
# The output holds one row per respondent in the order of the raw file: the row number,
# the three assignment variables, the answers to the two offers, the covariates of the
# protocol before imputation and the six outcome items. Panel identifiers and text
# answers of the raw file are left out.

args <- commandArgs(trailingOnly = TRUE)
env <- new.env()
load(args[1], envir = env)
plain <- function(v) {
  a <- unclass(v)
  attributes(a) <- NULL
  a
}
d <- as.data.frame(lapply(env$tmp, plain), stringsAsFactors = FALSE)
stopifnot(nrow(d) == 1565)

ticked <- function(v) as.numeric(!is.na(v))
party <- with(d, ifelse(pid_init == 1 & pid_dem_str %in% 3, 1,
  ifelse(pid_init == 1 & pid_dem_str %in% 2, 2,
  ifelse(pid_init %in% c(3, 4) & pid_ind_ln %in% 2, 3,
  ifelse(pid_init %in% c(3, 4) & pid_ind_ln %in% 3, 4,
  ifelse(pid_init %in% c(3, 4) & pid_ind_ln %in% 1, 5,
  ifelse(pid_init == 2 & pid_rep_str %in% 2, 6,
  ifelse(pid_init == 2 & pid_rep_str %in% 3, 7, NA))))))))

out <- data.frame(
  row = seq_len(nrow(d)),
  forced = as.numeric(d$D == "0"),
  forced_condition = ifelse(d$D == "0", c("0" = "control", "1" = "general", "2" = "personal")[d$Z], NA),
  offer = ifelse(d$D == "1", c("1" = "general", "2" = "personal")[d$Z_ch], NA),
  accepted = ifelse(d$D == "1",
    ifelse(d$Z_ch == "1", 2 - d$abt_treat_choice_gen, 2 - d$abt_treat_choice_per), NA),
  age = ifelse(d$demo_age > 1000, 2023 - d$demo_age, d$demo_age),
  woman = as.numeric(d$demo_gender == 7),
  man = as.numeric(d$demo_gender == 3),
  white = ticked(d$demo_race_1),
  black = ticked(d$demo_race_2),
  hispanic = ticked(d$demo_race_6),
  asian = ticked(d$demo_race_4),
  education = d$demo_ed,
  income = ifelse(d$demo_income == 13, NA, d$demo_income),
  income_refused = as.numeric(d$demo_income == 13),
  ideology = d$demo_libcon,
  party = party,
  legal_pre_1 = d$tc_legal_scale_pre_1 - 4,
  legal_pre_2 = d$tc_legal_scale_pre_2 - 4,
  legal_pre_3 = d$tc_legal_scale_pre_3 - 4,
  legal_pre_4 = d$tc_legal_scale_pre_4 - 4,
  legal_pre_5 = d$tc_legal_scale_pre_5 - 4,
  legal_pre_6 = d$tc_legal_scale_pre_6 - 4,
  knowledge = d$abort_knowledge,
  importance = d$tc_abort_important,
  influence_personal = d$abort_info_1 - 6,
  influence_friends_family = d$abort_info_2 - 6,
  influence_news = d$abort_info_3 - 6,
  influence_social = d$abort_info_4 - 6,
  influence_religion = d$abort_info_5 - 6,
  influence_politicians = d$abort_info_6 - 6,
  legal_post_1 = d$tc_legal_scale_post_1 - 4,
  legal_post_2 = d$tc_legal_scale_post_2 - 4,
  legal_post_3 = d$tc_legal_scale_post_3 - 4,
  legal_post_4 = d$tc_legal_scale_post_4 - 4,
  legal_post_5 = d$tc_legal_scale_post_5 - 4,
  legal_post_6 = d$tc_legal_scale_post_6 - 4
)
write.csv(out, args[2], row.names = FALSE, na = "")
cat("rows:", nrow(out), "columns:", ncol(out), "\n")
