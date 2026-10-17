# ============================================================
# GLMM analysis for Section 4 (Table 2, Figure 8, Appendix Table B.1 + DHARMa diagnostics)
# Single-file analysis script with commented steps.
#
# Runs as-is in RStudio (Source) or with `Rscript glmm_walk.R`: the settings below default to the
# 3-class grid on macro-F1; change `response` to analyse another metric. Environment variables
# with the same names override them (python study.py glmm and reproduce.py use those).
#
# One beta GLMM on all observations. Extreme outliers are only reported: they would be removed
# only if the DHARMa diagnostics of the full-data model failed.
#
# Input (built by python study.py glmm, tools/make_cls_grid_glmm_input.py):
#   - results/cls_grid/significance/cls_grid_metrics_by_mode_fold.csv
# Outputs (next to the input, suffixed with the metric):
#   - table2_glmm_contrasts_<metric>.csv   Holm-adjusted pairwise modality contrasts (odds ratios)
#   - figure8_paired_<metric>.csv / .png / .pdf    fold-level F1 difference, fusion minus Street View,
#                                                  per backbone (observed values, not model estimates)
#   - emmeans_by_modality_<metric>.csv / .png / .pdf   estimated marginal means by modality (supplementary)
#   - tableB1_anova_<metric>.csv            type-III Wald chi-square tests
#   - dharma_tests_<metric>.csv (statistics + p), dharma_residuals_<metric>.csv (scaled residuals),
#     dharma_plots_<metric>.pdf
#   - forest_fusion_vs_street_<metric>.png / .pdf   fusion vs street odds ratios per backbone (supplementary)
# ============================================================

# 1) Pre-processing / package load
# tidyverse components used below (the tidyverse meta-package itself is not required)
library(dplyr)
library(readr)
library(tidyr)
library(stringr)
library(ggplot2)
library(glmmTMB)
library(performance)
library(car)
library(DHARMa)
library(rstatix)   # identify_outliers()
library(emmeans)   # marginal means + contrasts

# ---- Settings ------------------------------------------------------------
# metric to analyse, a column of the input: f1, accuracy, qwk, recall, amae (macro-averaged MAE, MAE^M)
response <- Sys.getenv("GLMM_RESPONSE", unset = "f1")
out_dir <- file.path("results", "cls_grid", "significance")
input_csv <- Sys.getenv("GLMM_INPUT_CSV", unset = file.path(out_dir, "cls_grid_metrics_by_mode_fold.csv"))
out_table2_csv <- Sys.getenv("TABLE2_OUT_CSV", unset = file.path(out_dir, paste0("table2_glmm_contrasts_", response, ".csv")))
out_fig8_png <- Sys.getenv("FIG8_OUT_PNG", unset = file.path(out_dir, paste0("figure8_paired_", response, ".png")))
out_fig8_pdf <- Sys.getenv("FIG8_OUT_PDF", unset = file.path(out_dir, paste0("figure8_paired_", response, ".pdf")))
out_fig8_csv <- sub("\\.png$", ".csv", out_fig8_png)
out_anova_csv <- Sys.getenv("ANOVA_OUT_CSV", unset = file.path(out_dir, paste0("tableB1_anova_", response, ".csv")))
side_dir <- dirname(out_table2_csv)
out_dharma_tests_csv <- file.path(side_dir, paste0("dharma_tests_", response, ".csv"))
out_dharma_resid_csv <- file.path(side_dir, paste0("dharma_residuals_", response, ".csv"))
out_dharma_pdf <- file.path(side_dir, paste0("dharma_plots_", response, ".pdf"))
out_emm_csv <- file.path(side_dir, paste0("emmeans_by_modality_", response, ".csv"))
out_emm_png <- file.path(side_dir, paste0("emmeans_by_modality_", response, ".png"))
out_emm_pdf <- file.path(side_dir, paste0("emmeans_by_modality_", response, ".pdf"))
out_forest_png <- file.path(side_dir, paste0("forest_fusion_vs_street_", response, ".png"))
out_forest_pdf <- file.path(side_dir, paste0("forest_fusion_vs_street_", response, ".pdf"))

# relative paths are from the repository root: in RStudio, move there (the folder of this script)
if (interactive() && requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
  script <- rstudioapi::getSourceEditorContext()$path
  if (nzchar(script)) setwd(dirname(script))
}

if (!file.exists(input_csv)) {
  stop(paste0("Missing input file: ", input_csv, " (working directory: ", getwd(),
              "). Run from the repository root, or build it with: python study.py glmm"))
}

df <- read_csv(input_csv, show_col_types = FALSE)
if (!response %in% names(df)) stop(paste("Missing response column:", response))
df$y <- df[[response]]
message("Response: ", response)
assumption_summary <- list()

# create run id for random intercept
df$run <- interaction(df$model, df$fold, sep=":")

# Ensure categorical predictors are factors with dropped unused levels
df <- df %>%
  mutate(
    mode = factor(mode),
    model = factor(model),
    run = factor(run)
  ) %>%
  droplevels()
# sum-to-zero contrasts: the type-III tests of Table B.1 then test each main effect averaged over
# the other factor (with treatment contrasts they would test it at the reference level only).
# This only reparameterises the model: fitted values, Table 2 and Figure 8 do not change.
contrasts(df$mode) <- contr.sum(nlevels(df$mode))
contrasts(df$model) <- contr.sum(nlevels(df$model))

# --- Outlier detection (by condition), reported only ------------------------
# Extreme values (3 x IQR) within each mode x model group; kept in the data
out_tbl <- df %>%
  group_by(mode, model) %>%
  identify_outliers(y) %>%
  ungroup()

assumption_summary$outliers <- list(
  detected = nrow(out_tbl),
  extreme  = sum(out_tbl$is.extreme),
  table    = out_tbl
)

# Build fixed-effects formula dynamically to avoid single-level factor crashes
candidate_terms <- c("mode", "model")
valid_terms <- candidate_terms[sapply(df[candidate_terms], function(x) nlevels(factor(x)) >= 2)]
fixed_rhs <- if (length(valid_terms) == 0) "1" else paste(valid_terms, collapse = " * ")
model_formula <- as.formula(paste("y ~", fixed_rhs, "+ (1 | run)"))

message("Using fixed effects: ", fixed_rhs)

# 2) Beta GLMM with random intercept on run (all observations)
fit_tmb <- glmmTMB(
  model_formula,
  family = beta_family(link = "logit"),
  data = df,
  control = glmmTMBControl(
    optimizer = optim,
    optArgs = list(method = "BFGS"),
    optCtrl = list(maxit = 1e5)
  )
)
summary(fit_tmb)

# Table B.1: type-III Wald chi-square tests of the fixed effects
a <- car::Anova(fit_tmb, type = 3)
anova_tbl <- data.frame(term = rownames(a), chisq = a[["Chisq"]], df = a[["Df"]], p = a[["Pr(>Chisq)"]],
                        row.names = NULL)
print(anova_tbl)
write_csv(anova_tbl, out_anova_csv)
message("Wrote Table B.1 (ANOVA) to: ", out_anova_csv)

# 3) Convergence check
assumption_summary$convergence <- fit_tmb$fit$convergence

# 4) Singularity check
assumption_summary$singularity <- check_singularity(fit_tmb, tolerance = 1e-3)

# 5) Normality (not required for beta GLMM; kept for continuity)
if (interactive()) {
  par(mfrow = c(1,2))
  qqnorm(resid(fit_tmb)); qqline(resid(fit_tmb))
  plot(fitted(fit_tmb), resid(fit_tmb), xlab = "Fitted", ylab = "Residuals"); abline(h = 0, lty = 2)
  par(mfrow = c(1,1))
}

sw <- shapiro.test(sample(resid(fit_tmb), size = min(5000, length(resid(fit_tmb)))))
assumption_summary$normality <- list(
  shapiro_p = sw$p.value,
  pass = sw$p.value > 0.05
)

# 6) Homogeneity of variance (not required for beta GLMM; kept for continuity)
df$grp <- interaction(df$mode, df$model, drop = TRUE)
lv <- leveneTest(resid(fit_tmb) ~ grp, data = df)
assumption_summary$homogeneity <- list(
  levene_p = lv[["Pr(>F)"]][1],
  pass = lv[["Pr(>F)"]][1] > 0.05
)

# 7) Collinearity
assumption_summary$collinearity <- check_collinearity(fit_tmb)

# 8) DHARMa (most relevant for GLMMs)
set.seed(1)
sim <- simulateResiduals(fittedModel = fit_tmb, n = 1000)

# DHARMa tests with their statistics: KS test of uniformity (D), dispersion (ratio of simulated to
# observed residual SD), outliers (observed share of residuals outside the simulation envelope)
u <- testUniformity(sim, plot = FALSE)
d <- testDispersion(sim, plot = FALSE)
o <- testOutliers(sim, plot = FALSE)
dharma_tbl <- data.frame(
  test = c("uniformity (KS)", "dispersion", "outliers"),
  statistic_name = c("D", "dispersion ratio", "outliers (observed / expected share)"),
  statistic = c(unname(u$statistic), unname(d$statistic), unname(o$estimate)),
  expected = c(NA, 1, unname(o$null.value)),
  p = c(u$p.value, d$p.value, o$p.value),
  n_obs = sim$nObs, n_sim = sim$nSim
)
print(dharma_tbl)
write_csv(dharma_tbl, out_dharma_tests_csv)

# per-observation scaled (quantile) residuals, as plotted by DHARMa
dharma_resid <- df %>%
  transmute(mode, model, fold, y, fitted = fitted(fit_tmb), scaled_residual = sim$scaledResiduals)
write_csv(dharma_resid, out_dharma_resid_csv)

assumption_summary$DHARMa <- list(uniformity_p = u$p.value, dispersion_p = d$p.value, outliers_p = o$p.value)

# Diagnostic plots: QQ + residuals vs fitted, then residuals vs each predictor (on screen in RStudio, always to PDF)
dharma_plots <- function() {
  plot(sim, main = "DHARMa")
  par(mfrow = c(1,2))
  plotResiduals(sim, df$mode,  main = "Residuals vs modality")
  plotResiduals(sim, df$model, main = "Residuals vs backbone")
  par(mfrow = c(1,1))
}
if (interactive()) dharma_plots()
pdf(out_dharma_pdf, width = 10, height = 6)
dharma_plots()
invisible(dev.off())
message("Wrote DHARMa diagnostics to: ", out_dharma_tests_csv, ", ", out_dharma_resid_csv, " and ", out_dharma_pdf)

# ============================================================
# 9) Table 2: Holm-adjusted pairwise contrasts on the response
# ============================================================

# odds ratios between modalities (averaged over backbones); CIs are Bonferroni-adjusted (emmeans
# cannot apply Holm to intervals), p values Holm-adjusted
sum_df <- as.data.frame(summary(pairs(emmeans(fit_tmb, ~ mode, type = "response"), adjust = "holm"),
                                infer = c(TRUE, TRUE), type = "response"))
est_col <- if ("estimate" %in% names(sum_df)) "estimate" else "odds.ratio"
z_col <- if ("z.ratio" %in% names(sum_df)) "z.ratio" else "t.ratio"
lo_col <- if ("lower.CL" %in% names(sum_df)) "lower.CL" else "asymp.LCL"
hi_col <- if ("upper.CL" %in% names(sum_df)) "upper.CL" else "asymp.UCL"
table2_out <- sum_df %>%
  transmute(
    contrast = as.character(contrast),
    estimate = .data[[est_col]],
    SE = .data[["SE"]],
    df = if ("df" %in% names(sum_df)) .data[["df"]] else Inf,
    z = .data[[z_col]],
    p_adj = .data[["p.value"]],
    ci_low = .data[[lo_col]],
    ci_high = .data[[hi_col]]
  ) %>%
  mutate(contrast = str_replace_all(contrast, c("satellite" = "aerial", "combined" = "late fusion",
                                                "dual" = "dual encoder")))
write_csv(table2_out, out_table2_csv)
message("Wrote Table 2 contrasts to: ", out_table2_csv)

# ============================================================
# 10) Supplementary: estimated marginal mean of the response by modality
# ============================================================

# model-adjusted means on the response scale, averaged over backbones, with 95% CIs
emm_full <- as.data.frame(summary(emmeans(fit_tmb, ~ mode), type = "response", infer = c(TRUE, FALSE)))
lo_col <- if ("lower.CL" %in% names(emm_full)) "lower.CL" else "asymp.LCL"
hi_col <- if ("upper.CL" %in% names(emm_full)) "upper.CL" else "asymp.UCL"
mode_names <- c(street = "Street View", aerial = "Aerial", combined = "Late fusion", dual = "Dual encoder")
emm_out <- emm_full %>%
  transmute(mode = unname(mode_names[as.character(mode)]), response = .data[["response"]], SE = .data[["SE"]],
            lower.CL = .data[[lo_col]], upper.CL = .data[[hi_col]])

# significance against Street View, from the Holm-adjusted contrasts of Table 2
table2_label <- c("Aerial" = "aerial", "Late fusion" = "late fusion", "Dual encoder" = "dual encoder")
p_vs_street <- function(m) {
  if (m == "Street View") return(NA_real_)
  hit <- table2_out$contrast %in% c(paste(table2_label[[m]], "/ street"), paste("street /", table2_label[[m]]))
  table2_out$p_adj[hit]
}
emm_out$p_adj_vs_street <- vapply(emm_out$mode, p_vs_street, numeric(1))
emm_out$marker <- ifelse(emm_out$mode == "Street View", "Street View (reference)",
                         ifelse(emm_out$p_adj_vs_street < 0.05, "Differs from Street View (Holm p < 0.05)",
                                "Not significantly different from Street View"))
write_csv(emm_out, out_emm_csv)

metric_names <- c(f1 = "macro-F1", accuracy = "accuracy", qwk = "QWK", recall = "recall",
                  amae = "MAE\u1D39")
metric_label <- if (response %in% names(metric_names)) metric_names[[response]] else response
emm_out$mode <- factor(emm_out$mode, levels = rev(unname(mode_names)))  # Street View at the top
g_emm <- ggplot(emm_out, aes(x = response, y = mode)) +
  geom_errorbar(aes(xmin = lower.CL, xmax = upper.CL), width = 0.15, orientation = "y", color = "gray35", linewidth = 0.6) +
  geom_point(aes(shape = marker), size = 3, color = "black", fill = "white", stroke = 0.9) +
  # filled = significantly different from Street View, hollow = not, diamond = the reference itself
  scale_shape_manual(values = c("Street View (reference)" = 23,
                                "Differs from Street View (Holm p < 0.05)" = 16,
                                "Not significantly different from Street View" = 21),
                     breaks = c("Street View (reference)", "Differs from Street View (Holm p < 0.05)",
                                "Not significantly different from Street View"),
                     drop = FALSE, name = NULL) +
  labs(x = paste0("Estimated marginal mean ", metric_label, " (95% CI)"), y = NULL) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.y = element_blank(),
        axis.text.y = element_text(size = 10, color = "black"),
        legend.position = "bottom", legend.direction = "vertical", legend.text = element_text(size = 9))
if (interactive()) print(g_emm)
ggsave(out_emm_png, g_emm, width = 6, height = 3.6, dpi = 300)
ggsave(out_emm_pdf, g_emm, width = 6, height = 3.6)
message("Wrote estimated marginal means to: ", out_emm_csv, ", ", out_emm_png, " and ", out_emm_pdf)

# ============================================================
# 10b) Figure 8: paired fold-level difference, fusion minus Street View, per backbone
# ============================================================

# delta_(m,k) = metric(fusion, backbone m, fold k) - metric(Street View, m, k): observed values, paired by fold
backbone_names <- c(swin_base = "Swin-B", vit_base = "ViT-B", deit_base = "DeiT-B", vgg16 = "VGG16",
                    googlenet = "GoogLeNet", alexnet = "AlexNet")
street_vals <- df %>% filter(mode == "street") %>% transmute(model = as.character(model), fold, street = y)
paired <- df %>%
  filter(mode %in% c("combined", "dual")) %>%
  transmute(model = as.character(model), fold, mode = as.character(mode), fusion = y) %>%
  inner_join(street_vals, by = c("model", "fold")) %>%
  mutate(delta = fusion - street,
         comparison = factor(ifelse(mode == "combined", "Late fusion", "Dual encoder"),
                             levels = c("Late fusion", "Dual encoder")),
         backbone = factor(unname(backbone_names[model]), levels = unname(backbone_names))) %>%
  arrange(backbone, comparison, fold)
write_csv(paired %>% select(backbone, comparison, fold, fusion, street, delta), out_fig8_csv)

# per panel and comparison: mean difference and how many of the folds improve on Street View
paired_summary <- paired %>%
  group_by(backbone, comparison) %>%
  summarise(mean_delta = mean(delta), n_better = sum(delta > 0), n = n(), .groups = "drop")
print(as.data.frame(paired_summary))
y_top <- max(paired$delta) + 0.15 * diff(range(paired$delta))

# legend: the point (one fold), the solid bar (mean over folds) and the dashed line (no difference)
lab_point <- "One spatial fold"
lab_mean <- "Mean over the 10 folds"
lab_zero <- "No difference from Street View"
g_paired <- ggplot(paired, aes(x = comparison, y = delta)) +
  geom_hline(aes(yintercept = 0, linetype = lab_zero), color = "gray45") +
  geom_point(aes(shape = lab_point), position = position_jitter(width = 0.08, height = 0, seed = 1),
             size = 2, fill = "gray70", color = "gray25", stroke = 0.4) +
  geom_errorbar(data = paired_summary, aes(x = comparison, ymin = mean_delta, ymax = mean_delta, linetype = lab_mean),
                inherit.aes = FALSE, width = 0.4, linewidth = 0.9, color = "black") +
  geom_text(data = paired_summary, aes(x = comparison, y = y_top, label = paste0(n_better, "/", n, " > 0")),
            inherit.aes = FALSE, size = 3, color = "gray25") +
  facet_wrap(~ backbone, nrow = 2) +
  scale_shape_manual(values = setNames(21, lab_point), name = NULL) +
  # both line layers draw in each line key: per-key colour and width make each key look like its own line
  scale_linetype_manual(values = setNames(c("solid", "22"), c(lab_mean, lab_zero)),
                        breaks = c(lab_mean, lab_zero), name = NULL) +
  guides(shape = guide_legend(order = 1, override.aes = list(size = 2.5)),
         linetype = guide_legend(order = 2, override.aes = list(colour = c("black", "gray45"),
                                                                linewidth = c(0.9, 0.5)))) +
  labs(x = NULL, y = paste0("Difference in ", metric_label, " (fusion \u2212 Street View)")) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        strip.text = element_text(size = 10, face = "bold"),
        axis.text.x = element_text(size = 9, color = "black"),
        panel.border = element_rect(fill = NA, color = "gray85"),
        legend.position = "bottom", legend.text = element_text(size = 9),
        legend.key.width = unit(3, "lines"))
if (interactive()) print(g_paired)
ggsave(out_fig8_png, g_paired, width = 7.5, height = 5.4, dpi = 300)
ggsave(out_fig8_pdf, g_paired, width = 7.5, height = 5.4, device = cairo_pdf)  # cairo: draws the minus sign
message("Wrote Figure 8 (paired fold differences) to: ", out_fig8_csv, ", ", out_fig8_png, " and ", out_fig8_pdf)

# ============================================================
# 11) Supplementary forest plot: fusion vs street odds ratios per backbone
# ============================================================

# EMMs on logit scale for odds ratios
by_vars <- intersect("model", valid_terms)
emm_formula <- if (length(by_vars) > 0) {
  as.formula(paste("~ mode |", paste(by_vars, collapse = " * ")))
} else {
  ~ mode
}
emm_forest <- emmeans(fit_tmb, emm_formula, type = "link")

# Contrasts: late fusion vs street, dual encoder vs street (if levels exist)
mode_levels <- levels(df$mode)
contrast_method <- list()
if (all(c("street", "combined") %in% mode_levels)) {
  w <- setNames(rep(0, length(mode_levels)), mode_levels)
  w["street"] <- -1; w["combined"] <- 1
  contrast_method[["late_vs_street"]] <- unname(w)
}
if (all(c("street", "dual") %in% mode_levels)) {
  w <- setNames(rep(0, length(mode_levels)), mode_levels)
  w["street"] <- -1; w["dual"] <- 1
  contrast_method[["dual_vs_street"]] <- unname(w)
}
if (length(contrast_method) == 0) {
  stop("Forest plot contrasts require mode levels including 'street' and at least one of {'combined','dual'}.")
}

contr_forest <- contrast(
  emm_forest,
  method = contrast_method,
  by = by_vars,
  adjust = "none"
)

sum_forest <- as.data.frame(summary(contr_forest, infer = c(TRUE, TRUE)))
ci_low_col <- if ("lower.CL" %in% names(sum_forest)) "lower.CL" else "asymp.LCL"
ci_high_col <- if ("upper.CL" %in% names(sum_forest)) "upper.CL" else "asymp.UCL"

# Holm adjustment within each conditioning cell (if any)
if (length(by_vars) > 0) {
  sum_forest <- sum_forest %>%
    group_by(across(all_of(by_vars))) %>%
    mutate(p_adj = p.adjust(p.value, method = "holm")) %>%
    ungroup()
} else {
  sum_forest <- sum_forest %>%
    mutate(p_adj = p.adjust(p.value, method = "holm"))
}

plot_df <- sum_forest %>%
  mutate(
    odds_ratio = exp(estimate),
    or_low = exp(.data[[ci_low_col]]),
    or_high = exp(.data[[ci_high_col]]),
    significant = p_adj < 0.05,
    contrast_label = dplyr::recode(
      contrast,
      "late_vs_street" = "late fusion vs street",
      "dual_vs_street" = "dual encoder vs street"
    ),
    cell = if ("model" %in% names(sum_forest)) {
      as.character(model)
    } else {
      "all data"
    }
  )

g <- ggplot(plot_df, aes(x = odds_ratio, y = cell)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "gray50") +
  geom_errorbar(aes(xmin = or_low, xmax = or_high), width = 0.2, orientation = "y", color = "gray40") +
  geom_point(aes(shape = significant), size = 2.5, fill = "black") +
  facet_wrap(~ contrast_label, ncol = 1, scales = "free_y") +
  scale_x_log10() +
  scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 1)) +
  labs(
    x = "Odds ratio (log scale)",
    y = "Backbone",
    title = "Fusion vs street (odds ratios by backbone)"
  ) +
  theme_minimal(base_size = 11) +
  theme(
    panel.grid.minor = element_blank(),
    axis.text.y = element_text(size = 9),
    legend.position = "none"
  )

ggsave(out_forest_png, g, width = 7.5, height = 9, dpi = 300)
ggsave(out_forest_pdf, g, width = 7.5, height = 9)
message("Wrote supplementary forest plot to: ", out_forest_png, " and ", out_forest_pdf)

assumption_summary
