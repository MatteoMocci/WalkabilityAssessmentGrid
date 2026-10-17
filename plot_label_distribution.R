# ============================================================
# Label distribution figures: the averaged rating of the two raters (1-5 in half steps) with the
# cut points of the 3-class aggregation, and the resulting 3-class distribution.
#
# Runs as-is in RStudio (Source) or with `Rscript plot_label_distribution.R` from the repository root.
#
# Input:
#   - folds.csv (mean_rating per labelled point)
# Outputs (results/label_distribution/):
#   - label_distribution.csv               counts per mean rating and per class
#   - labels_5class.png / .pdf             mean rating distribution with the aggregation cut points
#   - labels_3class.png / .pdf             3-class distribution
# ============================================================

library(dplyr)
library(readr)
library(ggplot2)

# ---- Settings ------------------------------------------------------------
input_csv <- "folds.csv"
out_dir <- file.path("results", "label_distribution")
# 3-class aggregation of the mean rating, as in run_ordinal.py (BINS[3])
class_of <- function(m) ifelse(m <= 2, 1L, ifelse(m <= 3.5, 2L, 3L))
class_names <- c("1" = "Class 1 (Low)\n1–2", "2" = "Class 2 (Medium)\n2.5–3.5", "3" = "Class 3 (High)\n4–5")
class_fill <- c("1" = "#F8CECC", "2" = "#FFF2CC", "3" = "#D5E8D4")

# relative paths are from the repository root: in RStudio, move there (the folder of this script)
if (interactive() && requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
  script <- rstudioapi::getSourceEditorContext()$path
  if (nzchar(script)) setwd(dirname(script))
}
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

pts <- read_csv(input_csv, show_col_types = FALSE)
n_total <- nrow(pts)

# ---- Counts ----------------------------------------------------------------
by_rating <- pts %>%
  count(mean_rating, name = "n") %>%
  mutate(class = class_of(mean_rating), pct = 100 * n / n_total)
by_class <- by_rating %>%
  group_by(class) %>%
  summarise(n = sum(n), .groups = "drop") %>%
  mutate(pct = 100 * n / n_total, label = unname(class_names[as.character(class)]))
write_csv(bind_rows(by_rating %>% transmute(level = "mean rating", value = mean_rating, class, n, pct),
                    by_class %>% transmute(level = "class", value = class, class, n, pct)),
          file.path(out_dir, "label_distribution.csv"))
print(as.data.frame(by_rating)); print(as.data.frame(by_class))

theme_labels <- theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
        axis.text = element_text(color = "black"))

# ---- Mean rating with the cut points ---------------------------------------
# bars sit at positions 1..9 (ratings 1, 1.5, ..., 5): the cuts fall between 2 and 2.5 (3.5) and 3.5 and 4 (6.5)
levels_r <- sort(unique(by_rating$mean_rating))
by_rating$pos <- match(by_rating$mean_rating, levels_r)
cuts <- c(max(by_rating$pos[by_rating$class == 1]), max(by_rating$pos[by_rating$class == 2])) + 0.5
y_max <- max(by_rating$n)
# class header: name and rating range (bold), then the class total and its share of all points
spans <- by_rating %>% group_by(class) %>% summarise(mid = mean(range(pos)), .groups = "drop") %>%
  left_join(by_class %>% select(class, n, pct), by = "class") %>%
  mutate(title = gsub("\n", ": ", class_names[as.character(class)]),
         total = sprintf("%s points (%.1f%%)", format(n, big.mark = ","), pct))

g5 <- ggplot(by_rating, aes(x = pos, y = n)) +
  geom_col(aes(fill = factor(class)), width = 0.75, color = "gray45", linewidth = 0.3) +
  geom_text(aes(label = n), vjust = -0.4, size = 3, color = "gray20") +
  geom_vline(xintercept = cuts, linetype = "22", color = "black", linewidth = 0.6) +
  geom_text(data = spans, aes(x = mid, y = y_max * 1.24, label = title),
            inherit.aes = FALSE, size = 3.4, fontface = "bold") +
  geom_text(data = spans, aes(x = mid, y = y_max * 1.155, label = total),
            inherit.aes = FALSE, size = 3.1, color = "gray20") +
  scale_fill_manual(values = class_fill, guide = "none") +
  scale_x_continuous(breaks = seq_along(levels_r), labels = format(levels_r, nsmall = 1)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.02)), limits = c(0, y_max * 1.3)) +
  labs(x = "Expected perceived walkability score", y = "Number of points") +
  theme_labels
if (interactive()) print(g5)
ggsave(file.path(out_dir, "labels_5class.png"), g5, width = 7, height = 3.8, dpi = 300)
ggsave(file.path(out_dir, "labels_5class.pdf"), g5, width = 7, height = 3.8, device = cairo_pdf)

# ---- 3-class distribution ----------------------------------------------------
by_class$label <- factor(by_class$label, levels = unname(class_names))
g3 <- ggplot(by_class, aes(x = label, y = n)) +
  geom_col(aes(fill = factor(class)), width = 0.6, color = "gray45", linewidth = 0.3) +
  scale_fill_manual(values = class_fill, guide = "none") +
  geom_text(aes(label = sprintf("%d (%.1f%%)", n, pct)), vjust = -0.4, size = 3.2, color = "gray20") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.02)), limits = c(0, max(by_class$n) * 1.12)) +
  labs(x = NULL, y = "Number of points") +
  theme_labels
if (interactive()) print(g3)
ggsave(file.path(out_dir, "labels_3class.png"), g3, width = 4.5, height = 3.8, dpi = 300)
ggsave(file.path(out_dir, "labels_3class.pdf"), g3, width = 4.5, height = 3.8, device = cairo_pdf)
message("Wrote label distribution figures to: ", out_dir)
