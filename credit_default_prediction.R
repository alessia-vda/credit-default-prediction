# ================================================================ #
#   CREDIT DEFAULT PREDICTION — Data Mining Project                #
#   Université Côte d'Azur | L3 Mathematics | 2024–2025           #
#   Author: Alessia Van der Auwermeulen                            #
# ================================================================ #
# Objective: Build a classifier to predict whether a bank client
# will default on a loan. Primary metric: recall on the default
# class (minimise false negatives = avoid lending to risky clients)
#
# Structure:
#   1. Data loading & preprocessing
#   2. Exploratory data analysis (EDA)
#   3. Feature engineering — derived variables
#   4. Model comparison (rpart, C5.0, tree, SVM, NaiveBayes, nnet)
#   5. Advanced evaluation (confusion matrices, recall, ROC, AUC)
#   6. Final model selection & prediction on new clients
# ================================================================ #

rm(list = ls())

# ---------------------------------------------------------------- #
# REQUIRED PACKAGES                                                 #
# ---------------------------------------------------------------- #

# Uncomment to install:
# install.packages(c("ggplot2", "gridExtra", "randomForest",
#                    "rpart", "rpart.plot", "C50", "tree",
#                    "e1071", "naivebayes", "nnet", "ROCR"))

library(ggplot2)
library(gridExtra)
library(randomForest)
library(rpart)
library(rpart.plot)
library(C50)
library(tree)
library(e1071)
library(naivebayes)
library(nnet)
library(ROCR)


# ================================================================ #
# STEP 1 — DATA LOADING & PREPROCESSING                            #
# ================================================================ #

# Load training data (6,000 clients with default label)
defaut <- read.csv("credit_data_train.csv",
                   header = TRUE, sep = ",", dec = ".", stringsAsFactors = TRUE)

summary(defaut)
str(defaut)
head(defaut)

# Convert 'education' to ordered factor
defaut$education <- factor(defaut$education,
                           levels = c("Niveau bac", "Bac+2", "Bac+3", "Bac+4", "Bac+5 et plus"),
                           ordered = TRUE)

# Replace encoded missing values (999 → NA) and impute with median
defaut$age[defaut$age == 999]         <- NA
defaut$adresse[defaut$adresse == 999] <- NA
defaut$age[is.na(defaut$age)]         <- median(defaut$age, na.rm = TRUE)
defaut$adresse[is.na(defaut$adresse)] <- median(defaut$adresse, na.rm = TRUE)

# Remove non-informative columns if present
cols_to_remove <- intersect(c("client", "categorie"), colnames(defaut))
defaut <- defaut[, !(colnames(defaut) %in% cols_to_remove)]

# Convert target to factor
defaut$defaut <- as.factor(defaut$defaut)


# ================================================================ #
# STEP 2 — EXPLORATORY DATA ANALYSIS (EDA)                         #
# ================================================================ #

# Outlier inspection via boxplots
boxplot(defaut$debcred,  main = "Boxplot — Credit-to-Debt Ratio")
boxplot(defaut$age,      main = "Boxplot — Age")
boxplot(defaut$emploi,   main = "Boxplot — Employment Tenure")

# Log-transformed boxplots for skewed variables
boxplot(log(defaut$revenus  + 1), main = "Boxplot — Income (log)")
boxplot(log(defaut$debcarte + 1), main = "Boxplot — Card Debt (log)")
boxplot(log(defaut$autres   + 1), main = "Boxplot — Other Debts (log)")

# Inspect extreme outlier: high income but still defaulted
defaut[which(defaut$revenus > 2000), ]

# Class distribution
pie(table(defaut$defaut),    main = "Default Distribution")
pie(table(defaut$education), main = "Education Level Distribution")

# Histograms coloured by default class
g1 <- qplot(age,      data = defaut, fill = defaut, main = "Age Distribution")
g2 <- qplot(emploi,   data = defaut, fill = defaut, main = "Employment Tenure")
g3 <- qplot(adresse,  data = defaut, fill = defaut, main = "Address Tenure")
g4 <- qplot(revenus,  data = defaut, fill = defaut, binwidth = 15, main = "Income")
g5 <- qplot(debcred,  data = defaut, fill = defaut, main = "Credit-to-Debt Ratio")
g6 <- qplot(debcarte, data = defaut, fill = defaut, binwidth = 1, main = "Card Debt")
g7 <- qplot(autres,   data = defaut, fill = defaut, binwidth = 5, main = "Other Debts")
grid.arrange(g1, g2, g3, g4, g5, g6, g7, ncol = 3)

# Contingency tables
options(digits = 2)
prop.table(table(defaut$education, defaut$defaut)) * 100

# Variable importance via Random Forest
rf_importance <- randomForest(defaut ~ ., data = defaut, importance = TRUE)
varImpPlot(rf_importance, main = "Variable Importance (Random Forest)")

# Scatter plots coloured by default class
qplot(revenus, debcred,  data = defaut, color = defaut) + geom_jitter(width = 1000)
qplot(debcarte, emploi,  data = defaut, color = defaut) + geom_jitter(height = 0.3)


# ================================================================ #
# STEP 3 — TRAIN / TEST SPLIT                                      #
# ================================================================ #

defaut_EA <- defaut[1:4000, ]   # Training set
defaut_ET <- defaut[4001:6000, ] # Test set


# ================================================================ #
# STEP 4 — FEATURE ENGINEERING & MODEL COMPARISON                  #
# ================================================================ #
# Four derived variables are tested one by one across all classifiers.
# Goal: identify which feature improves average accuracy the most.

test_feature <- function(feature_name, feature_formula) {
  cat("\n===== TESTING FEATURE:", feature_name, "=====\n")

  ea <- defaut_EA
  et <- defaut_ET

  ea[[feature_name]] <- eval(parse(text = feature_formula), ea)
  et[[feature_name]] <- eval(parse(text = feature_formula), et)

  rates <- c(
    rpart   = mean(predict(rpart(defaut ~ ., data = ea), et, type = "class") == et$defaut),
    C5.0    = mean(predict(C5.0(defaut ~ ., data = ea), et) == et$defaut),
    tree    = mean(predict(tree(defaut ~ ., data = ea), et, type = "class") == et$defaut),
    SVM     = mean(predict(svm(defaut ~ ., data = ea, kernel = "radial"), et) == et$defaut),
    NaiveBayes = mean(predict(naive_bayes(defaut ~ ., data = ea), et) == et$defaut),
    nnet    = mean(predict(nnet(defaut ~ ., data = ea, size = 5, decay = 0.01,
                               maxit = 200, trace = FALSE), et, type = "class") == et$defaut)
  )

  result <- as.data.frame(as.list(rates))
  names(result) <- paste0("Acc_", names(rates))
  result$Feature  <- feature_name
  result$Mean_Acc <- mean(rates)
  return(result)
}

# Test 4 derived features
res1 <- test_feature("Quotient_Emploi_Debcred",  "debcred / (emploi + 1)")
res2 <- test_feature("Ratio_Credit_Revenu",       "debcred / revenus")
res3 <- test_feature("Ratio_Dettes_Revenus",      "(debcred + debcarte + autres) / revenus")
res4 <- test_feature("Debcred_Autres",            "debcred + autres")

# Baseline (no added feature)
cat("\n===== BASELINE (no added feature) =====\n")
rates_base <- c(
  rpart = mean(predict(rpart(defaut ~ ., data = defaut_EA), defaut_ET, type = "class") == defaut_ET$defaut),
  C5.0  = mean(predict(C5.0(defaut ~ ., data = defaut_EA), defaut_ET) == defaut_ET$defaut),
  tree  = mean(predict(tree(defaut ~ ., data = defaut_EA), defaut_ET, type = "class") == defaut_ET$defaut),
  SVM   = mean(predict(svm(defaut ~ ., data = defaut_EA, kernel = "radial"), defaut_ET) == defaut_ET$defaut),
  NaiveBayes = mean(predict(naive_bayes(defaut ~ ., data = defaut_EA), defaut_ET) == defaut_ET$defaut),
  nnet  = mean(predict(nnet(defaut ~ ., data = defaut_EA, size = 5, decay = 0.01,
                            maxit = 200, trace = FALSE), defaut_ET, type = "class") == defaut_ET$defaut)
)
res5 <- as.data.frame(as.list(rates_base))
names(res5) <- paste0("Acc_", names(rates_base))
res5$Feature  <- "Baseline (none)"
res5$Mean_Acc <- mean(rates_base)

# Summary table
comparison_table <- rbind(res1, res2, res3, res4, res5)
print(comparison_table)
# Result: Quotient_Emploi_Debcred gives the highest mean accuracy → retained


# ================================================================ #
# STEP 5 — ADVANCED CLASSIFIER EVALUATION WITH BEST FEATURE        #
# ================================================================ #

# Build enriched datasets with the best feature
Defaut_QED_EA <- defaut_EA
Defaut_QED_ET <- defaut_ET

Defaut_QED_EA$Quotient_Emploi_Debcred <- defaut_EA$debcred / (defaut_EA$emploi + 1)
Defaut_QED_ET$Quotient_Emploi_Debcred <- defaut_ET$debcred / (defaut_ET$emploi + 1)

# Remove original columns that were combined into the derived feature
Defaut_QED_EA[, c("debcred", "emploi")] <- NULL
Defaut_QED_ET[, c("debcred", "emploi")] <- NULL


# --- rpart models ---
tree_rp1 <- rpart(defaut ~ ., Defaut_QED_EA, parms = list(split = "gini"),        control = rpart.control(minbucket = 15))
tree_rp2 <- rpart(defaut ~ ., Defaut_QED_EA, parms = list(split = "gini"),        control = rpart.control(minbucket = 5))
tree_rp3 <- rpart(defaut ~ ., Defaut_QED_EA, parms = list(split = "information"), control = rpart.control(minbucket = 10))
tree_rp4 <- rpart(defaut ~ ., Defaut_QED_EA, parms = list(split = "information"), control = rpart.control(minbucket = 5))

rpart.plot(tree_rp1, main = "rpart — Gini, minbucket=15")
rpart.plot(tree_rp2, cex = 0.7, main = "rpart — Gini, minbucket=5")

test_rp1 <- predict(tree_rp1, Defaut_QED_ET, type = "class")
test_rp2 <- predict(tree_rp2, Defaut_QED_ET, type = "class")
test_rp3 <- predict(tree_rp3, Defaut_QED_ET, type = "class")
test_rp4 <- predict(tree_rp4, Defaut_QED_ET, type = "class")


# --- C5.0 models ---
tree_C51 <- C5.0(defaut ~ ., Defaut_QED_EA, control = C5.0Control(minCases = 50, noGlobalPruning = FALSE))
tree_C52 <- C5.0(defaut ~ ., Defaut_QED_EA, control = C5.0Control(minCases = 50, noGlobalPruning = TRUE))
tree_C53 <- C5.0(defaut ~ ., Defaut_QED_EA, control = C5.0Control(minCases = 25, noGlobalPruning = FALSE))
tree_C54 <- C5.0(defaut ~ ., Defaut_QED_EA, control = C5.0Control(minCases = 25, noGlobalPruning = TRUE))

test_C51 <- predict(tree_C51, Defaut_QED_ET)
test_C52 <- predict(tree_C52, Defaut_QED_ET)
test_C53 <- predict(tree_C53, Defaut_QED_ET)
test_C54 <- predict(tree_C54, Defaut_QED_ET)


# --- tree() models ---
tree_tr1 <- tree(defaut ~ ., Defaut_QED_EA, split = "deviance", control = tree.control(nrow(Defaut_QED_EA), mincut = 100))
tree_tr2 <- tree(defaut ~ ., Defaut_QED_EA, split = "deviance", control = tree.control(nrow(Defaut_QED_EA), mincut = 50))
tree_tr3 <- tree(defaut ~ ., Defaut_QED_EA, split = "gini",     control = tree.control(nrow(Defaut_QED_EA), mincut = 100))
tree_tr4 <- tree(defaut ~ ., Defaut_QED_EA, split = "gini",     control = tree.control(nrow(Defaut_QED_EA), mincut = 70))

test_tr1 <- predict(tree_tr1, Defaut_QED_ET, type = "class")
test_tr2 <- predict(tree_tr2, Defaut_QED_ET, type = "class")
test_tr3 <- predict(tree_tr3, Defaut_QED_ET, type = "class")
test_tr4 <- predict(tree_tr4, Defaut_QED_ET, type = "class")


# --- Confusion matrices & recall ---
compute_recall <- function(mc) mc["Oui", "Oui"] / sum(mc["Oui", ])

mc_rp1 <- table(Defaut_QED_ET$defaut, test_rp1)
mc_rp2 <- table(Defaut_QED_ET$defaut, test_rp2)
mc_rp3 <- table(Defaut_QED_ET$defaut, test_rp3)
mc_rp4 <- table(Defaut_QED_ET$defaut, test_rp4)

mc_C51 <- table(Defaut_QED_ET$defaut, test_C51)
mc_C52 <- table(Defaut_QED_ET$defaut, test_C52)
mc_C53 <- table(Defaut_QED_ET$defaut, test_C53)
mc_C54 <- table(Defaut_QED_ET$defaut, test_C54)

mc_tr1 <- table(Defaut_QED_ET$defaut, test_tr1)
mc_tr2 <- table(Defaut_QED_ET$defaut, test_tr2)
mc_tr3 <- table(Defaut_QED_ET$defaut, test_tr3)
mc_tr4 <- table(Defaut_QED_ET$defaut, test_tr4)

cat("\n--- Recall (rpart) ---\n")
cat("rp1:", compute_recall(mc_rp1), "| rp2:", compute_recall(mc_rp2),
    "| rp3:", compute_recall(mc_rp3), "| rp4:", compute_recall(mc_rp4), "\n")

cat("\n--- Recall (C5.0) ---\n")
cat("C51:", compute_recall(mc_C51), "| C52:", compute_recall(mc_C52),
    "| C53:", compute_recall(mc_C53), "| C54:", compute_recall(mc_C54), "\n")

cat("\n--- Recall (tree) ---\n")
cat("tr1:", compute_recall(mc_tr1), "| tr2:", compute_recall(mc_tr2),
    "| tr3:", compute_recall(mc_tr3), "| tr4:", compute_recall(mc_tr4), "\n")


# --- ROC curves & AUC (best models from each family) ---
prob_rp  <- predict(tree_rp1, Defaut_QED_ET, type = "prob")[, "Oui"]
prob_C5  <- predict(tree_C51, Defaut_QED_ET, type = "prob")[, "Oui"]
prob_tr  <- predict(tree_tr2, Defaut_QED_ET, type = "vector")[, "Oui"]

pred_rp  <- prediction(prob_rp,  Defaut_QED_ET$defaut)
pred_C5  <- prediction(prob_C5,  Defaut_QED_ET$defaut)
pred_tr  <- prediction(prob_tr,  Defaut_QED_ET$defaut)

perf_rp  <- performance(pred_rp,  "tpr", "fpr")
perf_C5  <- performance(pred_C5,  "tpr", "fpr")
perf_tr  <- performance(pred_tr,  "tpr", "fpr")

plot(perf_rp, col = "forestgreen", lwd = 2, main = "ROC Curves")
plot(perf_C5, add = TRUE, col = "blue", lwd = 2)
plot(perf_tr, add = TRUE, col = "red",  lwd = 2)
legend("bottomright",
       legend = c("rpart", "C5.0", "tree (selected)"),
       col = c("forestgreen", "blue", "red"), lwd = 2)

cat("\nAUC rpart:", unlist(performance(pred_rp, "auc")@y.values), "\n")
cat("AUC C5.0 :", unlist(performance(pred_C5, "auc")@y.values), "\n")
cat("AUC tree :", unlist(performance(pred_tr, "auc")@y.values), "\n")


# --- SVM models ---
svm1 <- svm(defaut ~ ., data = Defaut_QED_EA, kernel = "linear", cost = 0.1)
svm2 <- svm(defaut ~ ., data = Defaut_QED_EA, kernel = "linear", cost = 1)
svm3 <- svm(defaut ~ ., data = Defaut_QED_EA, kernel = "radial",  cost = 1)
svm4 <- svm(defaut ~ ., data = Defaut_QED_EA, kernel = "radial",  cost = 10, gamma = 0.1)

cat("\n--- SVM Accuracy ---\n")
cat("svm1:", mean(predict(svm1, Defaut_QED_ET) == Defaut_QED_ET$defaut), "\n")
cat("svm2:", mean(predict(svm2, Defaut_QED_ET) == Defaut_QED_ET$defaut), "\n")
cat("svm3:", mean(predict(svm3, Defaut_QED_ET) == Defaut_QED_ET$defaut), "\n")
cat("svm4:", mean(predict(svm4, Defaut_QED_ET) == Defaut_QED_ET$defaut), "\n")


# --- Neural network models ---
eval_nnet <- function(model, data, name) {
  cat("\n====", name, "====\n")
  pred <- predict(model, data, type = "class")
  mc   <- table(data$defaut, pred)
  print(mc)
  if (all(dim(mc) == c(2, 2))) {
    cat(sprintf("Recall      : %.4f\n", mc[2,2] / (mc[2,2] + mc[2,1])))
    cat(sprintf("Precision   : %.4f\n", mc[2,2] / (mc[2,2] + mc[1,2])))
    cat(sprintf("Specificity : %.4f\n", mc[1,1] / (mc[1,1] + mc[1,2])))
  }
}

nnet1 <- nnet(defaut ~ ., data = Defaut_QED_EA, size = 3, decay = 0.01, maxit = 200, trace = FALSE)
nnet2 <- nnet(defaut ~ ., data = Defaut_QED_EA, size = 5, decay = 0.01, maxit = 200, trace = FALSE)
nnet3 <- nnet(defaut ~ ., data = Defaut_QED_EA, size = 3, decay = 0.1,  maxit = 200, trace = FALSE)
nnet4 <- nnet(defaut ~ ., data = Defaut_QED_EA, size = 5, decay = 0.1,  maxit = 200, trace = FALSE)

eval_nnet(nnet1, Defaut_QED_ET, "nnet1 — size=3, decay=0.01")
eval_nnet(nnet2, Defaut_QED_ET, "nnet2 — size=5, decay=0.01")
eval_nnet(nnet3, Defaut_QED_ET, "nnet3 — size=3, decay=0.1")
eval_nnet(nnet4, Defaut_QED_ET, "nnet4 — size=5, decay=0.1")


# ================================================================ #
# STEP 6 — FINAL MODEL: tree_tr2                                   #
# ================================================================ #
# Selected for: highest recall on default class (61.3%)
# Accuracy: 77.8% | Recall: 61.3% | AUC: 0.781
# Interpretable decision rules based on Quotient_Emploi_Debcred

cat("\n=== FINAL MODEL: tree_tr2 ===\n")
print(mc_tr2)
cat("Accuracy :", mean(test_tr2 == Defaut_QED_ET$defaut), "\n")
cat("Recall   :", compute_recall(mc_tr2), "\n")


# ================================================================ #
# STEP 7 — PREDICTION ON NEW CLIENTS                               #
# ================================================================ #

new_clients <- read.csv("credit_data_new_clients.csv", stringsAsFactors = TRUE)

# Apply same preprocessing as training data
new_clients$client <- as.character(new_clients$client)
if ("categorie" %in% colnames(new_clients)) new_clients$categorie <- NULL

new_clients$age[new_clients$age == 999]         <- NA
new_clients$adresse[new_clients$adresse == 999] <- NA
new_clients$age[is.na(new_clients$age)]         <- median(new_clients$age, na.rm = TRUE)
new_clients$adresse[is.na(new_clients$adresse)] <- median(new_clients$adresse, na.rm = TRUE)

new_clients$education <- factor(new_clients$education,
                                levels = c("Niveau bac", "Bac+2", "Bac+3", "Bac+4", "Bac+5 et plus"),
                                ordered = TRUE)

# Apply best derived feature
new_clients$Quotient_Emploi_Debcred <- new_clients$debcred / (new_clients$emploi + 1)
new_clients[, c("emploi", "debcred")] <- NULL

# Predict with final model
predicted_class <- predict(tree_tr2, new_clients, type = "class")
predicted_proba <- predict(tree_tr2, new_clients, type = "vector")
probability     <- round(mapply(function(cl, p) p[cl],
                                cl = predicted_class,
                                p  = split(predicted_proba, row(predicted_proba))), 4)

# Save results
results <- data.frame(
  client         = new_clients$client,
  predicted_class = predicted_class,
  probability    = probability
)
write.csv(results, "predictions_new_clients.csv", row.names = FALSE)
cat("\nPredictions saved to: predictions_new_clients.csv\n")
cat("Preview:\n")
print(head(results, 10))
