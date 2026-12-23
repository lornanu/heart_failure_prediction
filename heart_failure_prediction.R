heart <- read.csv("heart.csv")
library(mice)
library(caret)
library(leaps)
library(bestglm)

head(heart)

#Cholesterol has rows equal to 0, and RestingBP has a 0 too - not possible
#Treat them as missing and impute

#------------- Data Preparation -------------------
str(heart)
heart$Sex <- factor(heart$Sex)
heart$ChestPainType <- factor(heart$ChestPainType)
heart$RestingECG <- factor(heart$RestingECG)
heart$ExerciseAngina <- factor(heart$ExerciseAngina)
heart$ST_Slope <- factor(heart$ST_Slope)
str(heart)

pairs(heart[,1:11],col=heart$Sex)

heart$Cholesterol[heart$Cholesterol==0]<- NA
heart$RestingBP[heart$RestingBP==0]<- NA

md.pattern(heart)

heart$HeartDisease <- factor(heart$HeartDisease,levels = c(0, 1),labels = c("No", "Yes"))

colSums(is.na(heart))

set.seed(1)

index <- createDataPartition(
  heart$HeartDisease,
  p = 0.8,
  list = FALSE
)

train <- heart[index, ]
test <- heart[-index, ]

#----------- Median Imputation ----------
chol_median <- median(train$Cholesterol, na.rm = TRUE)
bp_median <- median(train$RestingBP, na.rm = TRUE)

train$Cholesterol[is.na(train$Cholesterol)] <- chol_median
train$RestingBP[is.na(train$RestingBP)] <- bp_median
test$Cholesterol[is.na(test$Cholesterol)] <- chol_median
test$RestingBP[is.na(test$RestingBP)] <- bp_median

colSums(is.na(train))
colSums(is.na(test))

# ------- Best Subset Selection --------------
full_model <- glm(HeartDisease ~.,family=binomial,data=train)
best_AIC <- step(full_model,direction = "both",trace = 0)

summary(best_AIC)
bss_fit_AIC = bestglm(train, family=binomial, IC="AIC")
bss_fit_AIC$Subsets
best_AIC <- (bss_fit_AIC$ModelReport$Bestk)
#best according to AIC is 8 - age, sex, chestpaintype,restingbp, cholesterol, exercise angina, oldpeak, st_slope

bss_fit_BIC <-bestglm(train, family=binomial, IC="BIC")
bss_fit_BIC$Subsets
best_BIC <- (bss_fit_BIC$ModelReport$Bestk)
#best according to BIC is 7 - age, sex, chestpaintype, cholesterol, exercise angina, oldpeak, st_slope

#best subset plots
pnum <- 11
par(mfrow=c(1,2))
plot(0:pnum, bss_fit_AIC$Subsets$AIC, xlab="Number of predictors", ylab="AIC", type="b")
points(best_AIC, bss_fit_AIC$Subsets$AIC[best_AIC+1], col="hotpink", pch=16)

plot(0:pnum, bss_fit_BIC$Subsets$BIC, xlab="Number of predictors", ylab="BIC", type="b")
points(best_BIC, bss_fit_BIC$Subsets$BIC[best_BIC+1], col="hotpink", pch=16)

#------------- k-Fold Cross-Validation + Median Imputation -------------------
set.seed(1)
folds <- createFolds(train$HeartDisease,k = 5,returnTrain = TRUE)

approach <- trainControl(method="cv", number=5,index=folds)

full_model_kfold= train(HeartDisease~.,data=train, method="glm", trControl = approach)
print(full_model_kfold)


AIC_model_kfold= train(HeartDisease~.-Age-RestingBP-RestingECG,data=train, method="glm", trControl = approach)
print(AIC_model_kfold)


BIC_model_kfold= train(HeartDisease~.-Age-RestingBP -Cholesterol-RestingECG-MaxHR,data=train, method="glm", trControl = approach)
print(BIC_model_kfold)



#If your "improvement" is smaller than the fold-to-fold spread, it isn't real.

#Split before you scale or encode. Fitting a StandardScaler or target-encoder on the full dataset before the split leaks test information into training. Do it inside the CV loop, on the training fold only. This is the #1 reason a great CV score collapses on new data.
#Don't chase raw accuracy in a medical context. Missing a real heart-disease case (a false negative) is far worse than a false alarm. 
#Report recall and ROC-AUC alongside accuracy, and look at the confusion matrix, not just one number.

#fix the zero-values, StratifiedKFold, a gradient-boosted model (or even logistic regression with proper scaling), evaluated on ROC-AUC + recall. You'll often beat a fancier model that skipped steps 1 and 3.
