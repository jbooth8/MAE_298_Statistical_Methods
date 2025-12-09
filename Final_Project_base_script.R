# --- prep --------------------------------------------------------------------
library(tidyverse)
library(broom)
library(glmnet)     # for LASSO/Elastic Net
library(caret)      # for train/test split and resampling
library(dplyr)
library(effects)
library(ggplot2)
library(ggeffects)
library(psych)
library(effects)
library(tidyr)
library(ggResidpanel)

# This code pulls the data the csv files for draft combine data 
# Analyzes data to build a regression model that predicts draft pick number based upon the predictors of the specific combine event

# Get files loaded into df
df_21 <- read.csv("2021_stats.csv")
df_22 <- read.csv("2022_stats.csv")
df_23 <- read.csv("2023_stats.csv")
df_24 <- read.csv("2024_stats.csv")
df_25 <- read.csv("2025_stats.csv")

# rename columns of df
renamed_data_21 <- df_21 %>%
  rename(
    FortyYard  = "X40yd",
    Vertical   = "Vertical",
    BroadJump  = "Broad.Jump",
    BenchPress = "Bench",
    Weight     = "Wt",
    Ranking    = "Drafted"
  ) 
renamed_data_22 <- df_22 %>%
  rename(
    FortyYard  = "X40yd",
    Vertical   = "Vertical",
    BroadJump  = "Broad.Jump",
    BenchPress = "Bench",
    Weight     = "Wt",
    Ranking    = "Drafted"
  ) 
renamed_data_23 <- df_23 %>%
  rename(
    FortyYard  = "X40yd",
    Vertical   = "Vertical",
    BroadJump  = "Broad.Jump",
    BenchPress = "Bench",
    Weight     = "Wt",
    Ranking    = "Drafted"
  ) 
renamed_data_24 <- df_24 %>%
  rename(
    FortyYard  = "X40yd",
    Vertical   = "Vertical",
    BroadJump  = "Broad.Jump",
    BenchPress = "Bench",
    Weight     = "Wt",
    Ranking    = "Drafted"
  ) 
renamed_data_25 <- df_25 %>%
  rename(
    FortyYard  = "X40yd",
    Vertical   = "Vertical",
    BroadJump  = "Broad.Jump",
    BenchPress = "Bench",
    Weight     = "Wt",
    Ranking    = "Drafted"
  ) 

# Only select relevant columns
new_df_21 <- renamed_data_21 %>% select(FortyYard, Vertical, BroadJump, BenchPress, Weight, Ranking, Pos)
new_df_22 <- renamed_data_22 %>% select(FortyYard, Vertical, BroadJump, BenchPress, Weight, Ranking, Pos)
new_df_23 <- renamed_data_23 %>% select(FortyYard, Vertical, BroadJump, BenchPress, Weight, Ranking, Pos)
new_df_24 <- renamed_data_24 %>% select(FortyYard, Vertical, BroadJump, BenchPress, Weight, Ranking, Pos)
new_df_25 <- renamed_data_25 %>% select(FortyYard, Vertical, BroadJump, BenchPress, Weight, Ranking, Pos)

clean_df_21 <- new_df_21 %>% drop_na()
clean_df_22 <- new_df_22 %>% drop_na()
clean_df_23 <- new_df_23 %>% drop_na()
clean_df_24 <- new_df_24 %>% drop_na()
clean_df_25 <- new_df_25 %>% drop_na()

# Separate into positions
# 2021 stats
WR_21 <- clean_df_21 %>% filter(Pos == "WR") %>% select_if(is.numeric)
RB_21 <- clean_df_21 %>% filter(Pos == "RB") %>% select_if(is.numeric)
QB_21 <- clean_df_21 %>% filter(Pos == "QB") %>% select_if(is.numeric)
OL_21 <- clean_df_21 %>% filter(Pos == "OL") %>% select_if(is.numeric)
DL_21 <- clean_df_21 %>% filter(Pos == "DL") %>% select_if(is.numeric)
DB_21 <- clean_df_21 %>% filter(Pos == "DB") %>% select_if(is.numeric)
LB_21 <- clean_df_21 %>% filter(Pos == "LB") %>% select_if(is.numeric)


# Create panel plots to visualize initial datasets and observe indiviudal correlations between varaibles

# Plotting tests
pairs.panels(WR_21,
             method = "pearson",
             hist.col = "#00AFBB",
             density = TRUE,
             ellipses = TRUE,
             main = "WR Stats 2021")
pairs.panels(RB_21,
             method = "pearson",
             hist.col = "#00AFBB",
             density = TRUE,
             ellipses = TRUE,
             main = "RB Stats 2021")
pairs.panels(OL_21,
             method = "pearson",
             hist.col = "#00AFBB",
             density = TRUE,
             ellipses = TRUE,
             main = "OL Stats 2021")
pairs.panels(DB_21,
             method = "pearson",
             hist.col = "#00AFBB",
             density = TRUE,
             ellipses = TRUE,
             main = "DB Stats 2021")
pairs.panels(DL_21,
             method = "pearson",
             hist.col = "#00AFBB",
             density = TRUE,
             ellipses = TRUE,
             main = "DL Stats 2021")
pairs.panels(LB_21,
             method = "pearson",
             hist.col = "#00AFBB",
             density = TRUE,
             ellipses = TRUE,
             main = "LB Stats 2021")
pairs.panels(clean_df_21,
             method = "pearson",
             hist.col = "#00AFBB",
             density = TRUE,
             ellipses = TRUE,
             main = "All position Stats from year 2021*")
# pairs.panels(clean_df_22,
#              method = "pearson",
#              hist.col = "#00AFBB",
#              density = TRUE,
#              ellipses = TRUE,
#              main = "Stats year from 2022")
# pairs.panels(clean_df_23,
#              method = "pearson",
#              hist.col = "#00AFBB",
#              density = TRUE,
#              ellipses = TRUE,
#              main = "Stats year from 2023")
# pairs.panels(clean_df_24,
#              method = "pearson",
#              hist.col = "#00AFBB",
#              density = TRUE,
#              ellipses = TRUE,
#              main = "Stats year from 2024")
# pairs.panels(clean_df_25,
#              method = "pearson",
#              hist.col = "#00AFBB",
#              density = TRUE,
#              ellipses = TRUE,
#              main = "Stats year from 2025")

#######################
## Test function
plot_lm_diagnostics <- function(model, data = NULL) {
  if (is.null(data)) {
    data <- model$model
  }
  
  par(mfrow = c(2, 2))  # Standard layout for 4 base diagnostic plots
  
  # ---- 1. Residuals vs Fitted ----
  plot(model,
       which = 1,
       main = "Residuals vs Fitted")
  
  # ---- 2. Normal Q-Q ----
  plot(model,
       which = 2,
       main = "Normal Q-Q Plot")
  
  # ---- 3. Scale-Location ----
  plot(model,
       which = 3,
       main = "Scale-Location")
  
  # ---- 4. Residuals vs Leverage ----
  plot(model,
       which = 5,
       main = "Residuals vs Leverage")
  
  par(mfrow = c(1, 1))  # Reset
  
  # ---- 5. Histogram of residuals ----
  hist(residuals(model),
       main = "Histogram of Residuals",
       xlab = "Residuals",
       col = "lightblue",
       border = "white")
  
  # ---- 6. Actual vs Predicted ----
  preds <- predict(model)
  actual <- model$model[[1]]
  
  plot(actual, preds,
       pch = 19,
       col = "darkgray",
       main = "Actual vs Predicted",
       xlab = "Actual",
       ylab = "Predicted")
  abline(0, 1, col = "red", lwd = 2)
  
  # ---- 7. Regression line with 95% CI (only for 1 numeric predictor) ----
  if (length(model$coefficients) == 2) {
    predictor_name <- names(model$model)[2]
    
    library(ggplot2)
    
    print(
      ggplot(data, aes_string(x = predictor_name,
                              y = names(model$model)[1])) +
        geom_point() +
        geom_smooth(method = "lm", se = TRUE, color = "blue") +
        theme_minimal() +
        labs(title = "Regression with 95% Confidence Interval")
    )
  } else {
    message("Regression CI plot skipped: model has multiple predictors.")
  }
}
##########################

######################
# Q-Q plots for all variables
# ggplot for normality

df_long <- pivot_longer(clean_df_21, cols = where(is.numeric), names_to = "variable", values_to = "value")

ggplot(df_long, aes(sample = value)) +
  stat_qq() +
  stat_qq_line(col = "red") +
  facet_wrap(~ variable, scales = "free") +
  theme_bw()

#############################
# Shapiro Wilks test for normality and Q-Q plots 
# Select numeric columns
num_df <- WR_21_boxcox[, sapply(WR_21_boxcox, is.numeric), drop = FALSE]

cat("Testing", ncol(num_df), "numeric variables:\n")
print(names(num_df))
cat("\n")

# Run Shapiro tests
shapiro_results <- data.frame(
  variable = names(num_df),
  W = sapply(num_df, function(x) shapiro.test(x)$statistic),
  p_value = sapply(num_df, function(x) shapiro.test(x)$p.value),
  row.names = NULL
)

# Print results table
cat("=== Shapiro-Wilk Test Summary ===\n")
print(shapiro_results)
cat("\n")

# Make Q-Q plots
n <- ncol(num_df)
n_row <- ceiling(sqrt(n))
n_col <- ceiling(n / n_row)

par(mfrow = c(n_row, n_col))
for (i in seq_along(num_df)) {
  qqnorm(num_df[[i]], main = names(num_df)[i])
  qqline(num_df[[i]])
}

par(mfrow = c(1,1))  # reset plotting layout

# # Shapiro Wilks test for normality of the predictors 
# norm_test <- lapply(clean_df_21[, sapply(clean_df_21, is.numeric)], shapiro.test)
# print(norm_test)

###############
# Apply box-cox corrections to data 
library(MASS)
library(dplyr)

# 1. Select numeric variables
num_df <- DL_21

# 3. Apply Box–Cox transformation per variable
boxcox_transformed <- num_df %>% 
  mutate(across(
    everything(),
    ~ {
      bc <- boxcox(.x ~ 1)                     # Fit Box–Cox
      lambda <- bc$x[which.max(bc$y)]          # Best λ
      print(lambda)
      ((.x ^ lambda) - 1) / lambda             # Apply transform
     }
    # .names = "{.col}_boxcox"
  ))

par(mfrow = c(3, 3))
for (col in names(boxcox_transformed)) {
  qqnorm(boxcox_transformed[[col]], main = col)
  qqline(boxcox_transformed[[col]], col = "red")
}
par(mfrow = c(1, 1))


# 4. Bind the new variables to original dataframe
DL_21_boxcox <- boxcox_transformed


# Apply log transform to predictor variables to force normality


#########################################
# Run linear model for all positions
# WR
# Apply AIC to determine best linear model to use with the given predictor variables
full.model <- lm(Ranking ~., data = WR_21_boxcox)
empty.model <- lm(Ranking ~ 1, data = WR_21_boxcox)
step.model <- stepAIC(empty.model, scope = list(upper=full.model, lower=empty.model), direction = "both", trace = TRUE)
summary(step.model)

# Plotting R^2
shapiro.test(step.model$residuals)
res <- residuals(step.model)

ggplot(data.frame(res), aes(sample = res)) +
  stat_qq() +
  stat_qq_line(color = "red", size = 1) +
  theme_minimal() +
  labs(title = "Q–Q Plot of Residuals WR")

# RB
# Apply AIC to determine best linear model to use with the given predictor variables
full.model <- lm(Ranking ~., data = RB_21_boxcox)
empty.model <- lm(Ranking ~ 1, data = RB_21_boxcox)
RB_step.model <- stepAIC(empty.model, scope = list(upper=full.model, lower=empty.model), direction = "both", trace = TRUE)
print("RB STATS LINEAR MODEL SUMMARY")
summary(RB_step.model)

# Plotting R^2
shapiro.test(step.model$residuals)
res <- residuals(step.model)

ggplot(data.frame(res), aes(sample = res)) +
  stat_qq() +
  stat_qq_line(color = "red", size = 1) +
  theme_minimal() +
  labs(title = "Q–Q Plot of Residuals RB")

# OL
# Apply AIC to determine best linear model to use with the given predictor variables
full.model <- lm(Ranking ~., data = OL_21_boxcox)
empty.model <- lm(Ranking ~ 1, data = OL_21_boxcox)
step.model <- stepAIC(empty.model, scope = list(upper=full.model, lower=empty.model), direction = "both", trace = TRUE)
summary(step.model)

# Plotting R^2
shapiro.test(step.model$residuals)
res <- residuals(step.model)

ggplot(data.frame(res), aes(sample = res)) +
  stat_qq() +
  stat_qq_line(color = "red", size = 1) +
  theme_minimal() +
  labs(title = "Q–Q Plot of Residuals OL")

# DB
# Apply AIC to determine best linear model to use with the given predictor variables
full.model <- lm(Ranking ~., data = DB_21_boxcox)
empty.model <- lm(Ranking ~ 1, data = DB_21_boxcox)
step.model <- stepAIC(empty.model, scope = list(upper=full.model, lower=empty.model), direction = "both", trace = TRUE)
summary(step.model)

# Plotting R^2
shapiro.test(step.model$residuals)
res <- residuals(step.model)

ggplot(data.frame(res), aes(sample = res)) +
  stat_qq() +
  stat_qq_line(color = "red", size = 1) +
  theme_minimal() +
  labs(title = "Q–Q Plot of Residuals DB")

# LB
# Apply AIC to determine best linear model to use with the given predictor variables
full.model <- lm(Ranking ~., data = LB_21_boxcox)
empty.model <- lm(Ranking ~ 1, data = LB_21_boxcox)
step.model <- stepAIC(empty.model, scope = list(upper=full.model, lower=empty.model), direction = "both", trace = TRUE)
summary(step.model)

resid_panel(step.model, plots = "all")
plot_lm_diagnostics(step.model)

# Plotting R^2
shapiro.test(step.model$residuals)
res <- residuals(step.model)

ggplot(data.frame(res), aes(sample = res)) +
  stat_qq() +
  stat_qq_line(color = "red", size = 1) +
  theme_minimal() +
  labs(title = "Q–Q Plot of Residuals LB")

# DL
# Apply AIC to determine best linear model to use with the given predictor variables
full.model <- lm(Ranking ~., data = DL_21_boxcox)
empty.model <- lm(Ranking ~ 1, data = DL_21_boxcox)
step.model <- stepAIC(empty.model, scope = list(upper=full.model, lower=empty.model), direction = "both", trace = TRUE)
summary(step.model)

# Plotting R^2
shapiro.test(step.model$residuals)
res <- residuals(step.model)

ggplot(data.frame(res), aes(sample = res)) +
  stat_qq() +
  stat_qq_line(color = "red", size = 1) +
  theme_minimal() +
  labs(title = "Q–Q Plot of Residuals DL")

##### 
# Plot the regression data
library(ggplot2)

# Fit linear model
model_bc <- lm(Ranking ~ FortyYard, data = RB_21)

# Create regression plot with 95% CI
ggplot(RB_21, aes(x = FortyYard, y = Ranking)) +
  geom_point(size = 2, alpha = 0.7) +
  geom_smooth(method = "lm", se = TRUE, level = 0.95, linewidth = 1.2) +
  theme_minimal() +
  labs(
    title = "Regression Model with 95% Confidence Interval",
    x = "Predictor (x)",
    y = "Box–Cox Transformed Response (y_bc)"
  )

############
library(effects)

model_bc <- lm(Ranking ~ ., data = WR_21)

plot(allEffects(model_bc))

##################
library(ggplot2)

model_bc <- lm(Ranking ~ ., data = WR_21_boxcox)

# Get predictions + CI
pred <- predict(model_bc, interval = "confidence")
WR_21_boxcox$fit <- pred[,1]
WR_21_boxcox$lwr <- pred[,2]
WR_21_boxcox$upr <- pred[,3]

ggplot(WR_21_boxcox, aes(x = fit, y = Ranking)) +
  geom_point(size = 2, alpha = 0.7) +
  geom_line(aes(y = lwr), linetype = "dashed") +
  geom_line(aes(y = upr), linetype = "dashed") +
  geom_abline(intercept = 0, slope = 1, color = "blue") +
  theme_minimal() +
  labs(title = "Predicted vs Actual with 95% CI",
       x = "Actual (Box-Cox Transformed Ranking)",
       y = "Predicted")

#########################
library(car)

model_bc <- lm(Ranking ~ ., data = WR_21)

# Partial regression plots for each predictor
avPlots(model_bc)

################
ggplot(LB_21, aes(x = FortyYard, y = Ranking)) +
  geom_point() +
  stat_smooth(method = "lm")




######################################################



lm_model <- lm(Ranking ~ FortyYard + Weight + BroadJump,
               data = OL_21_boxcox)
summary(lm_model)
plot(allEffects(lm_model))
norm_test <- shapiro.test(lm_model$residuals)
norm_test


