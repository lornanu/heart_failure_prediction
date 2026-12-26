heart <- read.csv("heart.csv")
library(mice)
library(caret)
library(pROC)

head(heart)

#Cholesterol has rows equal to 0, and RestingBP has a 0 too - not possible
#Treat them as missing and impute

#------------- 01. Data Preparation -------------------
str(heart)
heart$Sex <- factor(heart$Sex)
heart$ChestPainType <- factor(heart$ChestPainType)
heart$RestingECG <- factor(heart$RestingECG)
heart$ExerciseAngina <- factor(heart$ExerciseAngina)
heart$ST_Slope <- factor(heart$ST_Slope)
str(heart)

pairs(heart[,1:11],col=heart$Sex)

#replacing the invalid 0 values with NA, which will later be imputed.
heart$Cholesterol[heart$Cholesterol==0]<- NA
heart$RestingBP[heart$RestingBP==0]<- NA

md.pattern(heart)

#turning heartdisease to be binary rather than an integer (no such thing as 0.5 heart disease)
heart$HeartDisease <- factor(heart$HeartDisease,levels = c(0, 1),labels = c("No", "Yes"))

colSums(is.na(heart))


set.seed(1)

#creating 80/20 split. leaving the 20% for the very end
index <- createDataPartition(heart$HeartDisease,p = 0.8,list = FALSE) 

#train is everything in the index (80% of data), and test is the remaining part
train <- heart[index, ]
test <- heart[-index, ]

#----------- 02. Median Imputation ----------
#we have to do imputation AFTER splitting data to reduce data leakage - using the same median from training
chol_median <- median(train$Cholesterol, na.rm = TRUE)
bp_median <- median(train$RestingBP, na.rm = TRUE)

train$Cholesterol[is.na(train$Cholesterol)] <- chol_median
train$RestingBP[is.na(train$RestingBP)] <- bp_median

test$Cholesterol[is.na(test$Cholesterol)] <- chol_median
test$RestingBP[is.na(test$RestingBP)] <- bp_median

colSums(is.na(train))
colSums(is.na(test))

# ------- 03. Best Subset Selection --------------
#stepwise selection
full_model <- glm(HeartDisease ~.,family=binomial,data=train)

AIC_fit <- step(full_model,direction = "both",trace = 0)
#trace = 0 is just to prevent the console from overfilling - it shows the process of selection
best_AIC <- formula(AIC_fit)

#best according to AIC is 8 - sex, chestpaintype,Cholesterol, FastingBS, MaxHR, ExerciseAngina, Oldpeak + St_slope

BIC_model <- step(full_model,direction = "both",
                  k = log(nrow(train)), #this is the BIC formula
                  trace = 0)

best_BIC <- formula(BIC_model)
#best according to BIC is 6 - sex, chestpaintype, fastingBS, exercise angina, oldpeak, st_slope

#note: variable selection might be better suited to be done within cross validation - for future consideration.


#------------- 04. k-Fold Cross-Validation -------------------
set.seed(1)
folds <- createFolds(train$HeartDisease,k = 5,returnTrain = TRUE) #creating 5 folds for CV

approach <- trainControl(method="cv", number=5,index=folds)

#--- comparing three different potential models
full_model_kfold= train(HeartDisease~.,data=train, method="glm", trControl = approach)
print(full_model_kfold)


AIC_model_kfold= train(best_AIC,data=train, method="glm", trControl = approach)
print(AIC_model_kfold)


BIC_model_kfold= train(best_BIC,data=train, method="glm", trControl = approach)
print(BIC_model_kfold)

#----------- 05. Testing Performance ---------------

BIC_model_pred <- predict(BIC_model_kfold, newdata = test)
confusionMatrix(BIC_model_pred,test$HeartDisease, positive = "Yes")


full_model_pred <- predict(full_model_kfold, newdata = test)
full_matrix <-confusionMatrix(full_model_pred,test$HeartDisease, positive = "Yes")
full_matrix
#the full model has better sensitivity, which is the most important metric here when considering heart disease -  it identifies more patients with heart disease at the chosen threshold.
#It is more detrimental to miss true heart disease, than to mistake heart disease when there isn't.



#ROC-AUC values
BIC_probs <- predict(BIC_model_kfold, newdata = test,type="prob")
bic_roc_result <- roc(response = test$HeartDisease,predictor = BIC_probs$Yes,levels = c("No", "Yes"),direction = "<")
auc(bic_roc_result)

full_probs <- predict(full_model_kfold, newdata = test,type="prob")
full_roc_result <- roc(response = test$HeartDisease,predictor = full_probs$Yes,levels = c("No", "Yes"),direction = "<")
auc(full_roc_result)


#plot ROC-AUC
plot(bic_roc_result,main = "ROC Curve - BIC Logistic Regression", col = "hotpink", lwd = 2)


plot(full_roc_result,main = "ROC Curve - Full Logistic Regression", col = "steelblue", lwd = 2,add=TRUE)
abline(a = 0, b = 1, lty = 2, col = "grey")


legend("bottomright",legend = c(
  paste0("Full Model (AUC = ", round(as.numeric(auc(full_roc_result)), 4), ")"),
  paste0("BIC Model (AUC = ", round(as.numeric(auc(bic_roc_result)), 4), ")")),
  col = c("steelblue", "hotpink"), lwd = 2)

#The ROC curve shows the trade-off between sensitivity and specificity. 
#Classifiers closer to the top-left corner indicate a better performance. 
#As a baseline, a random classifier is expected to give points lying along the diagonal (FPR = TPR).

#Both models shows a very good ROC curve.




