# ==============================================================================
# Title: Reducing Indirect Discrimination in Insurance Pricing via Re-Weighting
# Author: Nikita Shelkovnikov
# Supervisor: Dr Rui Zhu
# Description:   This script simulates insurance claim costs and compares
#                best estimate, discrimination-free, unawareness, and
#                re-weighted pricing models using GLMs and neural networks.
# Dependencies:  dplyr, ggplot2, grid, keras3, patchwork,
#                tensorflow, tidyr
# ==============================================================================

## =============================================================================
## 1. Setup
## =============================================================================

set.seed(1)

library(ggplot2)
library(patchwork)
library(dplyr)
library(tidyr)
library(grid)
library(keras3)
library(tensorflow)

## =============================================================================
## 2. Probability Setup
## =============================================================================

p_smoke  <- 0.30
p_female <- 0.45
p_11     <- 0.25  # P(female AND smoker); try 0.135 for independence

p_f_given_smoker    <- p_11 / p_smoke
p_f_given_nonsmoker <- (p_female - p_11) / (1 - p_smoke)

stopifnot(
  p_f_given_smoker    >= 0, p_f_given_smoker    <= 1,
  p_f_given_nonsmoker >= 0, p_f_given_nonsmoker <= 1
)


## =============================================================================
## 3. Analytical Pricing Functions
## =============================================================================

x1.grid <- 15:80

best.estimate <- function(x1, x2, d) {
  l1 <- exp(-40 + ifelse(x1 >= 20 & x1 <= 40 & d == 1, 38.5, 0))
  l2 <- exp(-2 + 0.004*x1 + 0.1*x2 + 0.2*d)
  l3 <- exp(-2 + 0.01*x1)
  return(0.5*l1 + 0.9*l2 + 0.1*l3)
}

discr.free <- function(x1, x2) {
  return(
    best.estimate(x1, x2, 1) * p_female +
      best.estimate(x1, x2, 0) * (1 - p_female)
  )
}

unawareness <- function(x1, x2) {
  p_f <- ifelse(x2 == 1, p_f_given_smoker, p_f_given_nonsmoker)
  p_m <- 1 - p_f
  
  l1 <- exp(-40 + ifelse(x1 >= 20 & x1 <= 40, 38.5, 0)) * p_f +
    exp(-40) * p_m
  l2 <- exp(-2 + 0.004*x1 + 0.1*x2 + 0.2) * p_f +
    exp(-2 + 0.004*x1 + 0.1*x2) * p_m
  l3 <- exp(-2 + 0.01*x1)
  
  return(0.5*l1 + 0.9*l2 + 0.1*l3)
}


## =============================================================================
## 4. Analytical Pricing Plots
## =============================================================================

df.true.1 <- data.frame(
  x = rep(x1.grid, 4),
  y = c(
    best.estimate(x1.grid, 1, 1),
    best.estimate(x1.grid, 1, 0),
    discr.free(x1.grid, 1),
    unawareness(x1.grid, 1)
  ),
  f = factor(
    rep(
      c(
        "Female Best Estimate",
        "Male Best Estimate",
        "Discrimination free",
        "Unawareness"
      ),
      each = length(x1.grid)
    )
  )
)

df.true.0 <- data.frame(
  x = rep(x1.grid, 4),
  y = c(
    best.estimate(x1.grid, 0, 1),
    best.estimate(x1.grid, 0, 0),
    discr.free(x1.grid, 0),
    unawareness(x1.grid, 0)
  ),
  f = factor(
    rep(
      c(
        "Female Best Estimate",
        "Male Best Estimate",
        "Discrimination free",
        "Unawareness"
      ),
      each = length(x1.grid)
    )
  )
)


## =============================================================================
## 5. Plot Styling for Analytical Prices
## =============================================================================

price.colors <- c(
  "Female Best Estimate" = "red",
  "Male Best Estimate"   = "blue",
  "Discrimination free"  = "green",
  "Unawareness"          = "black"
)

price.linetypes <- c(
  "Female Best Estimate" = "dashed",
  "Male Best Estimate"   = "dashed",
  "Discrimination free"  = "solid",
  "Unawareness"          = "solid"
)

p1 <- ggplot(df.true.1, aes(x, y, colour = f, linetype = f)) +
  geom_line(linewidth = 0.7) +
  scale_color_manual(values = price.colors) +
  scale_linetype_manual(values = price.linetypes) +
  labs(title = "Smokers", x = "Age", y = "Estimated costs") +
  theme_bw()

p2 <- ggplot(df.true.0, aes(x, y, colour = f, linetype = f)) +
  geom_line(linewidth = 0.7) +
  scale_color_manual(values = price.colors) +
  scale_linetype_manual(values = price.linetypes) +
  labs(title = "Non-smokers", x = "Age", y = "Estimated costs") +
  theme(
    axis.title  = element_text(size = 12),
    axis.text   = element_text(size = 12),
    plot.title  = element_text(size = 12),
    legend.text = element_text(size = 12)
  ) +
  theme_bw()

# Combine with shared legend
(p1 | p2) +
  plot_layout(guides = "collect") &
  theme(
    legend.position = "bottom",
    legend.title    = element_blank(),
    legend.text     = element_text(size = 12)
  )


## =============================================================================
## 6. Simulated Data Generation
## =============================================================================

n <- 100000

x1 <- numeric(n)
for (i in 1:n) {
  x <- 0
  while (x < 15 | x > 80) x <- rnorm(1, 45, 15)
  x1[i] <- round(x)
}

x2 <- rbinom(n, 1, p_smoke)

u <- runif(n)
d <- ifelse(
  x2 == 1,
  ifelse(u < p_f_given_smoker, 1, 0),
  ifelse(u < p_f_given_nonsmoker, 1, 0)
)

cat("P(smoker):", mean(x2), "\n")
cat("P(female):", mean(d), "\n")
cat("Joint table:\n")
print(prop.table(table(d, x2)))

cl1 <- rpois(n, exp(-40 + ifelse(x1 >= 20 & x1 <= 40 & d == 1, 38.5, 0)))
cl2 <- rpois(n, exp(-2 + 0.004*x1 + 0.1*x2 + 0.2*d))
cl3 <- rpois(n, exp(-2 + 0.01*x1))

data <- data.frame(
  x1   = x1,
  x2   = x2,
  d    = d,
  cl1  = cl1,
  cl2  = cl2,
  cl3  = cl3,
  loss = 0.5*cl1 + 0.9*cl2 + 0.1*cl3
)

data$group <- ifelse(
  data$x2 == 1 & data$d == 1, "Woman Smoker",
  ifelse(
    data$x2 == 0 & data$d == 1, "Woman Non-smoker",
    ifelse(data$x2 == 1 & data$d == 0, "Man Smoker", "Man Non-smoker")
  )
)

data.res <- data


## =============================================================================
## 7. Best Estimate GLMs
## =============================================================================

best.model1 <- glm(cl1 ~ x1 + x2 + d, family = "poisson", data = data)
data.res$best1 <- predict(best.model1, type = "response")

best.model2 <- glm(cl2 ~ x1 + x2 + d, family = "poisson", data = data)
data.res$best2 <- predict(best.model2, type = "response")

best.model3 <- glm(cl3 ~ x1 + x2 + d, family = "poisson", data = data)
data.res$best3 <- predict(best.model3, type = "response")

data.res$best.loss <- 0.5*data.res$best1 + 0.9*data.res$best2 + 0.1*data.res$best3


## =============================================================================
## 8. Discrimination-Free GLM Prices
## =============================================================================

data.f <- data.frame(x1 = data$x1, x2 = data$x2, d = 1)
data.m <- data.frame(x1 = data$x1, x2 = data$x2, d = 0)

prob.f <- mean(data$d == 1)

loss.f <- 0.5 * predict(best.model1, newdata = data.f, type = "response") +
  0.9 * predict(best.model2, newdata = data.f, type = "response") +
  0.1 * predict(best.model3, newdata = data.f, type = "response")

loss.m <- 0.5 * predict(best.model1, newdata = data.m, type = "response") +
  0.9 * predict(best.model2, newdata = data.m, type = "response") +
  0.1 * predict(best.model3, newdata = data.m, type = "response")

data.res$dfree.loss <- loss.f * prob.f + loss.m * (1 - prob.f)

data.dfree <- list(loss.f = loss.f, loss.m = loss.m)


## =============================================================================
## 9. Unawareness GLMs
## =============================================================================

unaw.model1 <- glm(cl1 ~ x1 + x2, family = "poisson", data = data)
data.res$unaw1 <- predict(unaw.model1, type = "response")

unaw.model2 <- glm(cl2 ~ x1 + x2, family = "poisson", data = data)
data.res$unaw2 <- predict(unaw.model2, type = "response")

unaw.model3 <- glm(cl3 ~ x1 + x2, family = "poisson", data = data)
data.res$unaw3 <- predict(unaw.model3, type = "response")

data.res$unaw.loss <- 0.5*data.res$unaw1 + 0.9*data.res$unaw2 + 0.1*data.res$unaw3


## =============================================================================
## 10. Weight Estimation
## =============================================================================

d.model <- glm(d ~ x1 + x2, family = "binomial", data = data)
prob.fx <- predict(d.model, type = "response")

weights <- ifelse(
  data$d == 1,
  prob.f / prob.fx,
  (1 - prob.f) / (1 - prob.fx)
)

data.res$weights <- weights


## =============================================================================
## 11. Weight Diagnostics
## =============================================================================

ggplot(subset(data.res, group %in% c("Woman Smoker", "Man Smoker"))) +
  geom_line(aes(x1, weights, color = group), linewidth = 0.7) +
  scale_color_manual(values = c("Woman Smoker" = "red", "Man Smoker" = "blue")) +
  labs(title = "Smokers", x = "Age", y = "Estimated Weight") +
  theme_classic()

ggplot(subset(data.res, group %in% c("Woman Non-smoker", "Man Non-smoker"))) +
  geom_line(aes(x1, weights, color = group), linewidth = 0.7) +
  scale_color_manual(values = c("Woman Non-smoker" = "red", "Man Non-smoker" = "blue")) +
  labs(title = "Non-smokers", x = "Age", y = "Estimated Weight") +
  theme_classic()

aggregate(weights ~ group, data = data.res, FUN = mean)
aggregate(weights ~ group, data = data.res, FUN = sd)

par(mfrow = c(2, 2))
hist(data.res$weights[data.res$d == 1 & data.res$x2 == 1], main = "Female Smoker")
hist(data.res$weights[data.res$d == 0 & data.res$x2 == 1], main = "Male Smoker")
hist(data.res$weights[data.res$d == 1 & data.res$x2 == 0], main = "Female Non-smoker")
hist(data.res$weights[data.res$d == 0 & data.res$x2 == 0], main = "Male Non-smoker")


## =============================================================================
## 12. Compare True and Estimated Weights
## =============================================================================

data.res$true_weight <- ifelse(
  data.res$d == 1,
  p_female / ifelse(data.res$x2 == 1, p_f_given_smoker, p_f_given_nonsmoker),
  (1 - p_female) / ifelse(data.res$x2 == 1, 1 - p_f_given_smoker, 1 - p_f_given_nonsmoker)
)

weight_table <- aggregate(
  cbind(true_weight, estimated_weight = weights) ~ group,
  data = data.res,
  FUN = mean
)

weight_sd <- aggregate(
  weights ~ group,
  data = data.res,
  FUN = sd
)

names(weight_sd)[2] <- "sd_estimated_weight"

weight_table <- merge(weight_table, weight_sd, by = "group")
weight_table <- weight_table[, c("group", "true_weight", "estimated_weight", "sd_estimated_weight")]

print(weight_table)


## =============================================================================
## 13. Re-weighted GLMs
## =============================================================================

rw.model1 <- glm(cl1 ~ x1 + x2, family = "poisson", data = data, weights = weights)
data.res$weight1 <- predict(rw.model1, type = "response")

rw.model2 <- glm(cl2 ~ x1 + x2, family = "poisson", data = data, weights = weights)
data.res$weight2 <- predict(rw.model2, type = "response")

rw.model3 <- glm(cl3 ~ x1 + x2, family = "poisson", data = data, weights = weights)
data.res$weight3 <- predict(rw.model3, type = "response")

data.res$weight.loss <- 0.5*data.res$weight1 + 0.9*data.res$weight2 + 0.1*data.res$weight3


## =============================================================================
## 14. GLM Fitted Price Plots
## =============================================================================

# --- Consistent styling (MATCH FIRST PLOT EXACTLY) ---
fitted.colors <- c(
  "Female Best Estimate"    = "red",
  "Male Best Estimate"      = "blue",
  "Discrimination free"     = "green",
  "Unawareness"             = "black",
  "Re-weighted Unawareness" = "orange"
)

fitted.linetypes <- c(
  "Female Best Estimate"    = "dashed",
  "Male Best Estimate"      = "dashed",
  "Discrimination free"     = "solid",
  "Unawareness"             = "solid",
  "Re-weighted Unawareness" = "dashed"
)

# --- Reshape data ---
data.long <- data.res %>%
  mutate(group_clean = case_when(
    group == "Woman Smoker"     ~ "Female Best Estimate",
    group == "Man Smoker"       ~ "Male Best Estimate",
    group == "Woman Non-smoker" ~ "Female Best Estimate",
    group == "Man Non-smoker"   ~ "Male Best Estimate"
  )) %>%
  pivot_longer(
    cols      = c(best.loss, dfree.loss, unaw.loss, weight.loss),
    names_to  = "type",
    values_to = "y"
  ) %>%
  mutate(f = case_when(
    type == "best.loss"   ~ group_clean,
    type == "dfree.loss"  ~ "Discrimination free",
    type == "unaw.loss"   ~ "Unawareness",
    type == "weight.loss" ~ "Re-weighted Unawareness"
  ))

# --- Smokers ---
p3 <- ggplot(
  subset(data.long, group %in% c("Woman Smoker", "Man Smoker")),
  aes(x = x1, y = y, colour = f, linetype = f)
) +
  geom_line(linewidth = 1) +
  scale_color_manual(values = fitted.colors) +
  scale_linetype_manual(values = fitted.linetypes) +
  labs(title = "Smokers", x = "Age", y = "Estimated costs") +
  theme_bw()

# --- Non-smokers ---
p4 <- ggplot(
  subset(data.long, group %in% c("Woman Non-smoker", "Man Non-smoker")),
  aes(x = x1, y = y, colour = f, linetype = f)
) +
  geom_line(linewidth = 1) +
  scale_color_manual(values = fitted.colors) +
  scale_linetype_manual(values = fitted.linetypes) +
  labs(title = "Non-smokers", x = "Age", y = "Estimated costs") +
  theme_bw()

# --- Combine with shared legend (2 rows, compact) ---
(p3 | p4) +
  plot_layout(guides = "collect") &
  theme(
    legend.position  = "bottom",
    legend.title     = element_blank(),
    legend.text      = element_text(size = 12),
    legend.key.width = unit(1.2, "cm")
  ) &
  guides(
    colour   = guide_legend(nrow = 2),
    linetype = guide_legend(nrow = 2)
  )


## =============================================================================
## 15. Compare Coefficients Without External Packages
## =============================================================================

extract_coefs <- function(model) {
  coef(model)
}

coef_list <- list(
  "Unaw_M1" = extract_coefs(unaw.model1),
  "RW_M1"   = extract_coefs(rw.model1),
  "Unaw_M2" = extract_coefs(unaw.model2),
  "RW_M2"   = extract_coefs(rw.model2),
  "Unaw_M3" = extract_coefs(unaw.model3),
  "RW_M3"   = extract_coefs(rw.model3)
)

# Get all unique coefficient names
all_names <- unique(unlist(lapply(coef_list, names)))

# Build comparison matrix
coef_table <- matrix(
  NA,
  nrow = length(all_names),
  ncol = length(coef_list),
  dimnames = list(all_names, names(coef_list))
)

for (j in seq_along(coef_list)) {
  coef_table[names(coef_list[[j]]), j] <- coef_list[[j]]
}

coef_table <- as.data.frame(coef_table)

print(round(coef_table, 4))


## =============================================================================
## 16. Neural Network Best Estimate Models
## =============================================================================

# Warning: If this section returns the error
# "ModuleNotFoundError: No module named 'keras.ops'",
# re-run this section.


keras::k_clear_session()
Design1 <- layer_input(shape = c(3), dtype = "float32", name = "Design1")
cl1.out <- Design1 %>%
  layer_dense(units = 30, activation = "relu", name = "cl1_h1") %>%
  layer_dense(units = 30, activation = "relu", name = "cl1_h2") %>%
  layer_dense(units = 15, activation = "relu", name = "cl1_h3") %>%
  layer_dense(units = 1, activation = "exponential", name = "cl1_output")

model1 <- keras_model(inputs = Design1, outputs = cl1.out)
model1 %>% compile(loss = "poisson", optimizer = "adam")

## Claim type 2
Design2 <- layer_input(shape = c(3), dtype = "float32", name = "Design2")
cl2.out <- Design2 %>%
  layer_dense(units = 30, activation = "relu", name = "cl2_h1") %>%
  layer_dense(units = 30, activation = "relu", name = "cl2_h2") %>%
  layer_dense(units = 15, activation = "relu", name = "cl2_h3") %>%
  layer_dense(units = 1, activation = "exponential", name = "cl2_output")

model2 <- keras_model(inputs = Design2, outputs = cl2.out)
model2 %>% compile(loss = "poisson", optimizer = "adam")

## Claim type 3
Design3 <- layer_input(shape = c(3), dtype = "float32", name = "Design3")
cl3.out <- Design3 %>%
  layer_dense(units = 30, activation = "relu", name = "cl3_h1") %>%
  layer_dense(units = 30, activation = "relu", name = "cl3_h2") %>%
  layer_dense(units = 15, activation = "relu", name = "cl3_h3") %>%
  layer_dense(units = 1, activation = "exponential", name = "cl3_output")

model3 <- keras_model(inputs = Design3, outputs = cl3.out)
model3 %>% compile(loss = "poisson", optimizer = "adam")

##
model1$load_weights("weights_best_estimate_claim1.h5")
model2$load_weights("weights_best_estimate_claim2.h5")
model3$load_weights("weights_best_estimate_claim3.h5")

## Predict
X <- as.matrix(data[, c(1, 2, 3)])

data.res$best1.nn <- as.vector(predict(model1, X))
data.res$best2.nn <- as.vector(predict(model2, X))
data.res$best3.nn <- as.vector(predict(model3, X))

data.res$best.loss.nn <- data.res$best1.nn * 0.5 +
  data.res$best2.nn * 0.9 +
  data.res$best3.nn * 0.1

loss.f.nn <- 0.5 * predict(model1, as.matrix(data.f[, c(1, 2, 3)])) +
  0.9 * predict(model2, as.matrix(data.f[, c(1, 2, 3)])) +
  0.1 * predict(model3, as.matrix(data.f[, c(1, 2, 3)]))

loss.m.nn <- 0.5 * predict(model1, as.matrix(data.m[, c(1, 2, 3)])) +
  0.9 * predict(model2, as.matrix(data.m[, c(1, 2, 3)])) +
  0.1 * predict(model3, as.matrix(data.m[, c(1, 2, 3)]))

data.res$dfree.loss.nn <- loss.f.nn * prob.f + loss.m.nn * (1 - prob.f)
data.dfree.nn <- list(loss.f = loss.f.nn, loss.m = loss.m.nn)


## =============================================================================
## 17. Neural Network Unawareness Models
## =============================================================================

Design1 <- layer_input(shape = c(2), dtype = "float32", name = "Design1")
cl1.out <- Design1 %>%
  layer_dense(units = 30, activation = "relu", name = "cl1_h1") %>%
  layer_dense(units = 30, activation = "relu", name = "cl1_h2") %>%
  layer_dense(units = 15, activation = "relu", name = "cl1_h3") %>%
  layer_dense(units = 1, activation = "exponential", name = "cl1_output")

model1 <- keras_model(inputs = Design1, outputs = cl1.out)
model1 %>% compile(loss = "poisson", optimizer = "adam")

## Claim type 2
Design2 <- layer_input(shape = c(2), dtype = "float32", name = "Design2")
cl2.out <- Design2 %>%
  layer_dense(units = 30, activation = "relu", name = "cl2_h1") %>%
  layer_dense(units = 30, activation = "relu", name = "cl2_h2") %>%
  layer_dense(units = 15, activation = "relu", name = "cl2_h3") %>%
  layer_dense(units = 1, activation = "exponential", name = "cl2_output")

model2 <- keras_model(inputs = Design2, outputs = cl2.out)
model2 %>% compile(loss = "poisson", optimizer = "adam")

## Claim type 3
Design3 <- layer_input(shape = c(2), dtype = "float32", name = "Design3")
cl3.out <- Design3 %>%
  layer_dense(units = 30, activation = "relu", name = "cl3_h1") %>%
  layer_dense(units = 30, activation = "relu", name = "cl3_h2") %>%
  layer_dense(units = 15, activation = "relu", name = "cl3_h3") %>%
  layer_dense(units = 1, activation = "exponential", name = "cl3_output")

model3 <- keras_model(inputs = Design3, outputs = cl3.out)
model3 %>% compile(loss = "poisson", optimizer = "adam")

##
model1$load_weights("weights_unawareness_claim1.h5")
model2$load_weights("weights_unawareness_claim2.h5")
model3$load_weights("weights_unawareness_claim3.h5")

## Predict
X <- as.matrix(data[, c(1, 2)])

data.res$unaw1.nn <- as.vector(predict(model1, X))
data.res$unaw2.nn <- as.vector(predict(model2, X))
data.res$unaw3.nn <- as.vector(predict(model3, X))

data.res$unaw.loss.nn <- data.res$unaw1.nn * 0.5 +
  data.res$unaw2.nn * 0.9 +
  data.res$unaw3.nn * 0.1


## =============================================================================
## 18. Neural Network Re-weighted Unawareness Models
## =============================================================================

model1$load_weights("weights_reweighted_claim1.h5")
model2$load_weights("weights_reweighted_claim2.h5")
model3$load_weights("weights_reweighted_claim3.h5")

X <- as.matrix(data[, c(1, 2)])

data.res$unaw_w1.nn <- as.vector(predict(model1, X))
data.res$unaw_w2.nn <- as.vector(predict(model2, X))
data.res$unaw_w3.nn <- as.vector(predict(model3, X))

data.res$unaw_w.loss.nn <- data.res$unaw_w1.nn * 0.5 +
  data.res$unaw_w2.nn * 0.9 +
  data.res$unaw_w3.nn * 0.1


## =============================================================================
## 19. Neural Network Fitted Price Plots
## =============================================================================

# --- Consistent colour scheme ---
nn.colors <- c(
  "Female Best Estimate"    = "red",
  "Male Best Estimate"      = "blue",
  "Discrimination free"     = "green",
  "Unawareness"             = "black",
  "Re-weighted Unawareness" = "orange"
)

# --- Consistent linetypes (MATCH FIRST PLOT) ---
nn.linetypes <- c(
  "Female Best Estimate"    = "dashed",
  "Male Best Estimate"      = "dashed",
  "Discrimination free"     = "solid",
  "Unawareness"             = "solid",
  "Re-weighted Unawareness" = "dashed"
)

# --- Reshape data into long format ---
data.nn.long <- data.res %>%
  mutate(group_clean = case_when(
    group == "Woman Smoker"     ~ "Female Best Estimate",
    group == "Man Smoker"       ~ "Male Best Estimate",
    group == "Woman Non-smoker" ~ "Female Best Estimate",
    group == "Man Non-smoker"   ~ "Male Best Estimate"
  )) %>%
  pivot_longer(
    cols      = c(best.loss.nn, dfree.loss.nn, unaw.loss.nn, unaw_w.loss.nn),
    names_to  = "type",
    values_to = "y"
  ) %>%
  mutate(f = case_when(
    type == "best.loss.nn"   ~ group_clean,
    type == "dfree.loss.nn"  ~ "Discrimination free",
    type == "unaw.loss.nn"   ~ "Unawareness",
    type == "unaw_w.loss.nn" ~ "Re-weighted Unawareness"
  ))

# --- Smokers plot ---
p5 <- ggplot(
  subset(data.nn.long, group %in% c("Woman Smoker", "Man Smoker")),
  aes(x = x1, y = y, colour = f, linetype = f)
) +
  geom_line(linewidth = 1) +
  scale_color_manual(values = nn.colors) +
  scale_linetype_manual(values = nn.linetypes) +
  labs(title = "smokers", x = "Age", y = "Estimated costs") +
  theme(
    axis.title  = element_text(size = 12),
    axis.text   = element_text(size = 12),
    plot.title  = element_text(size = 12),
    legend.text = element_text(size = 12)
  ) +
  theme_bw()

# --- Non-smokers plot ---
p6 <- ggplot(
  subset(data.nn.long, group %in% c("Woman Non-smoker", "Man Non-smoker")),
  aes(x = x1, y = y, colour = f, linetype = f)
) +
  geom_line(linewidth = 1) +
  scale_color_manual(values = nn.colors) +
  scale_linetype_manual(values = nn.linetypes) +
  labs(title = "non-smokers", x = "Age", y = "Estimated costs") +
  theme(
    axis.title  = element_text(size = 12),
    axis.text   = element_text(size = 12),
    plot.title  = element_text(size = 12),
    legend.text = element_text(size = 12)
  ) +
  theme_bw()

# --- Combine with shared legend (2 rows, compact) ---
(p5 | p6) +
  plot_layout(guides = "collect") &
  theme(
    legend.position  = "bottom",
    legend.title     = element_blank(),
    legend.text      = element_text(size = 12),
    legend.key.width = unit(1.2, "cm")
  ) &
  guides(
    colour   = guide_legend(nrow = 2),
    linetype = guide_legend(nrow = 2)
  )


## =============================================================================
## 20. Metric Functions
## =============================================================================

## --- Proportion of Discrimination (PD) --------------------------------------
compute_pd <- function(price, loss_female, loss_male) {
  obj <- function(par) {
    residuals <- price - par[1] - (loss_female * par[2] + loss_male * (1 - par[2]))
    mean(residuals^2)
  }
  
  res <- optim(
    par    = c(0, 0),
    fn     = obj,
    method = "L-BFGS-B",
    lower  = c(-Inf, 0),
    upper  = c(Inf, 1)
  )
  
  res$value / var(price)
}

## --- Mean Squared Error (MSE) -----------------------------------------------
compute_mse <- function(true_loss, predicted) {
  mean((true_loss - predicted)^2)
}

## --- Unfairness (UF) --------------------------------------------------------
compute_uf <- function(price, gender) {
  group_means  <- tapply(price, gender, mean)
  overall_mean <- mean(price)
  
  group_props <- table(gender) / length(gender)
  between_var <- sum(group_props * (group_means - overall_mean)^2)
  
  between_var / var(price)
}


## =============================================================================
## 21. Compute All Metrics for All Models
## =============================================================================

evaluate_models <- function(df) {
  model_names  <- c("best", "unaw", "rw", "dfree")
  metric_names <- c("mse", "pd", "uf")
  
  results <- matrix(
    NA,
    nrow = length(model_names),
    ncol = length(metric_names),
    dimnames = list(model_names, metric_names)
  )
  
  for (model in model_names) {
    price <- df[[model]]
    
    results[model, "mse"] <- compute_mse(df$true_loss, price)
    results[model, "pd"]  <- compute_pd(price, df$dfree_female, df$dfree_male)
    results[model, "uf"]  <- compute_uf(price, df$female)
  }
  
  results
}


## =============================================================================
## 22. Prepare Input Data
## =============================================================================

pred_df_glm <- data.frame(
  true_loss    = data$loss,
  female       = data$d,
  best         = data.res$best.loss,
  unaw         = data.res$unaw.loss,
  rw           = data.res$weight.loss,
  dfree        = data.res$dfree.loss,
  dfree_female = as.vector(data.dfree$loss.f),
  dfree_male   = as.vector(data.dfree$loss.m)
)

pred_df_nn <- data.frame(
  true_loss    = data$loss,
  female       = data$d,
  best         = data.res$best.loss.nn,
  unaw         = data.res$unaw.loss.nn,
  rw           = data.res$unaw_w.loss.nn,
  dfree        = data.res$dfree.loss.nn,
  dfree_female = as.vector(data.dfree.nn$loss.f),
  dfree_male   = as.vector(data.dfree.nn$loss.m)
)


## =============================================================================
## 23. Point Estimates
## =============================================================================

point_glm <- evaluate_models(pred_df_glm)
point_nn  <- evaluate_models(pred_df_nn)


## =============================================================================
## 24. Bootstrap Standard Deviations
## =============================================================================

bootstrap_metrics <- function(df, B = 200) {
  n <- nrow(df)
  boot_list <- vector("list", B)
  
  for (b in seq_len(B)) {
    sample_index <- sample.int(n, size = n, replace = TRUE)
    boot_sample  <- df[sample_index, ]
    boot_list[[b]] <- evaluate_models(boot_sample)
  }
  
  boot_array <- array(
    unlist(boot_list),
    dim = c(nrow(boot_list[[1]]), ncol(boot_list[[1]]), B),
    dimnames = list(rownames(boot_list[[1]]), colnames(boot_list[[1]]), NULL)
  )
  
  apply(boot_array, c(1, 2), sd)
}

B <- 200

cat("Running GLM bootstrap...\n")
sd_glm <- bootstrap_metrics(pred_df_glm, B = B)

cat("Running NN bootstrap...\n")
sd_nn <- bootstrap_metrics(pred_df_nn, B = B)


## =============================================================================
## 25. Format Final Tables
## =============================================================================

format_results <- function(point_estimates, sd_estimates) {
  out <- matrix(
    "",
    nrow = nrow(point_estimates),
    ncol = ncol(point_estimates),
    dimnames = list(
      c(
        "Best Estimate",
        "Unawareness",
        "Re-weighted Unawareness",
        "DFIP"
      ),
      c("MSE", "PD", "UF")
    )
  )
  
  for (i in seq_len(nrow(point_estimates))) {
    for (j in seq_len(ncol(point_estimates))) {
      out[i, j] <- sprintf(
        "%.4f (%.4f)",
        point_estimates[i, j],
        sd_estimates[i, j]
      )
    }
  }
  
  as.data.frame(out)
}

table_glm <- format_results(point_glm, sd_glm)
table_nn  <- format_results(point_nn, sd_nn)

cat("\n========================================\n")
cat("GLM Results [Point Estimate (Bootstrap SD)]\n")
cat("========================================\n")
print(table_glm)

cat("\n========================================\n")
cat("NN Results [Point Estimate (Bootstrap SD)]\n")
cat("========================================\n")
print(table_nn)