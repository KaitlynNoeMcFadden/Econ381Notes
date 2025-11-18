# =========== ECON 381/DTAN 300: Data Science for Social Scientists ============
# Week 8: Logistic Regression
# Name: Kaitlyn McFadden
# New commands: glm(), Accuracy()

library(data.table)
library(pdp)
library(MLmetrics)
library(trainsplit)

# Data Prep:
titanic = na.omit(fread('https://vincentarelbundock.github.io/Rdatasets/csv/carData/TitanicSurvival.csv',
                        stringsAsFactors = T)) # in data, if string vari take that
                        # vari and turn it into a factor, how R stores is
# Here, we use na.omit to drop observations with missing values, and set 
# stringsAsFactors = True, telling R to treat text-based variables as categorical.
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/carData/TitanicSurvival.html

# We'll also create a dummy variable based on the "survived" variable:
titanic[, survived_dum := ifelse(survived == 'yes', 1, 0)]

# This dataset, which I previewed in an earlier class, contains information
# on whether passengers survived the titanic, based on their sex, age, and
# the class of their ticket (1st, 2nd, or 3rd).

# =================== Part A: Why Use Logit Instead of OLS?=====================

# OLS regression is a popular model when the dependent variable is CONTINUOUS,
# such as the home price in our Saratoga homes dataset. When the dependent 
# variable is CATEGORICAL, LOGISTIC regression (also called "logit") is usually
# used instead. To see why, let's try running a plain old OLS regression using 
# "survived" as the dependent variable. 

mod_ols = lm(survived ~ sex + age + passengerClass, data = titanic)
summary(mod_ols) 

# The command doesn't even work, since lm() can't accept a FACTOR as a dependent
# variable (recall that a FACTOR is the datatype used by R to store categorical 
# variables). But we can still force the computer to run the regression if we
# use survived_dum instead. This variable contains the same information as 
# survived, and since it's a numeric value, lm() will accept it.

mod_ols = lm(survived_dum ~ sex + age + passengerClass, data = titanic)
summary(mod_ols) 

# Now at least the regression is running. Our estimated coefficients even seem
# to make sense; for example, the regression says that being male or older 
# decreases the passenger's chances of surviving the Titanic, which is 
# consistent with what we know about the disaster.

# The problem comes when we try to make PREDICTIONS using this model. Let's use 
# the code from last class to predict whether a given passenger will survive in 
# our dataset.

titanic[, prob_survived_ols := predict(mod_ols, newdata = titanic)]
head(titanic)

# As you can see, the regression sometimes predicts that a passenger's chance 
# of survival is greater than 100 percent! It's even possible to get negative 
# probabilities when using OLS in this way. Since it doesn't make sense to have 
# probabilities of less than 0% or greater than 100%, using OLS is a poor choice 
# in this situation. We can do better by running a LOGISTIC regression.

# ======================== Part B: Logistic Regression =========================

# The command below runs a logistic regression with the same variables as above.
mod_logit = glm(survived ~ sex + age + passengerClass,
                family = binomial(link = 'logit'), data = titanic)

# Let's breakdown this command:
# - We use glm() instead of lm(), which stands for generalized linear model. 
# - glm() can actually be used to run a variety of different types of regression
#   models. To order up a logistic regression, we set family = binomial, and 
#   link = logit. 
# - As before, we specify that the data we wish to use is the titanic dataset.

# Let's have a look at the results. Calling summary() on mod_logit produces
# the familiar table.
summary(mod_logit) # However...

# WARNING: These coefficients CAN NOT be interpreted like an OLS regression. 
# They ARE NOT marginal effects; in fact, there is no such thing as a single 
# marginal effect when using logit, as the effect of increasing an independent
# variable will change depending on its value. For our purposes, # only the 
# SIGN of these coefficients tells us useful information. A variable with a
# negative coefficient has a negative effect on the passenger's probability 
# of survival, and vice-versa.

# That being said, the interpretation of the P-value remains the same as before. 
# Here, we can say that all of the variables are statistically significant, 
# since they all have p-value less than .05.

# If we make predictions with logit, we will see that it solves the problem we
# saw with OLS; all of our predicted survival probabilities will lie between
# 0 and 1.

titanic[, prob_survived_logit := predict(mod_logit, newdata = titanic, type = 'response')]

# Note: The type = 'response' argument is required; otherwise, the predictions 
# will be given in terms of a raw logit score, not the actual probabilities.

# ================= Part C: Logit: Our First Non-linear Model ==================

# I mentioned above that the the marginal effects in this model are not constant.
# To understand why, let's examine the PDP for our logistic regression, and 
# compare it with that of OLS.

partial(mod_ols, pred.data = titanic, pred.var = 'age', plot = T) # OLS
partial(mod_logit, pred.data = titanic, pred.var = 'age', prob = T, plot = T) # Logit

# Note that for the logit PDP, we need to add the term "prob = T", otherwise, 
# we'll get a graph in terms of the raw logit score I mentioned previously 
# instead of the probabilities that we want to see.

# It may be a bit hard to see, but the PDP for our logistic regression is
# curved; it doesn't have the same slope throughout. We can make the pattern
# a bit more apparent by zooming out in the graph:

partial(mod_logit, pred.data = titanic, pred.var = 'age', 
        pred.grid = data.frame(age = 0:200), 
        prob = T, plot = T) # Logit

# With a non-linear model, the marginal effect of age varies depending on its
# value. For example, our PDP shows that being one year older lowers your
# probability of survival much more when you are young, compared to when you
# are old.

# Non-linear models have the potential to be much more accurate, since many 
# relationships in the real-world are not linear in nature. We'll see more 
# examples of this later in the class.

# =============== Part D: Cross-Validation with the Logit Model ================

# Recall that cross validation is a way to check the accuracy of our model, by
# setting aside some data for testing purposes prior to fitting the model. We'll
# use this technique to evaluate the performance of logit, and compare it to a
# regular regression. The procedure is the same as before, with one additional
# step.

# (1) We split the dataset into training and test sets.
trainsplit(titanic, trainpct = .75, seed = 123)
# put 75% of data in trainingset

# (2) We train both our logit and OLS models using our training set.
mod_ols = lm(survived_dum ~ sex + age + passengerClass, data = titanic_train)
mod_logit = glm(survived ~ sex + age + passengerClass, 
                family = binomial(link = 'logit'),
                data = titanic_train)

# (3) We predict survival probability in both the training and test sets:
titanic_train[, prob_survived_ols := predict(mod_ols, newdata = titanic_train)]
titanic_train[, prob_survived_logit := predict(mod_logit, newdata = titanic_train, type = 'response')]

titanic_test[, prob_survived_ols := predict(mod_ols, newdata = titanic_test)]
titanic_test[, prob_survived_logit := predict(mod_logit, newdata = titanic_test, type = 'response')]

# (4) To check our predictions against actual survival, we first round each 
# probability; that is, we say that a passenger will survive if their 
# probability of survival is greater than or equal to 50%.

titanic_train[, survived_pred_ols := ifelse(prob_survived_ols >= .5, 'yes', 'no')]
titanic_train[, survived_pred_logit := ifelse(prob_survived_logit >= .5, 'yes', 'no')]
titanic_test[, survived_pred_ols := ifelse(prob_survived_ols >= .5, 'yes', 'no')]
titanic_test[, survived_pred_logit := ifelse(prob_survived_logit >= .5, 'yes', 'no')]

# (5) Finally, we use the Accuracy() function to see which model did a better
# job at predicting actual survival.

Accuracy(titanic_train$survived, titanic_train$survived_pred_ols) # In sample accuracy OLS
Accuracy(titanic_train$survived, titanic_train$survived_pred_logit) # In sample accuracy Logit

Accuracy(titanic_test$survived, titanic_test$survived_pred_ols) # Out of sample accuracy OLS
Accuracy(titanic_test$survived, titanic_test$survived_pred_logit) # Out of sample accuracy Logit


# ================== Part E: Practice Using the Logit Model ====================

credit = na.omit(fread('https://vincentarelbundock.github.io/Rdatasets/csv/ISLR/Default.csv', 
               stringsAsFactors = T))

# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html

# This dataset, obtained from a bank, shows whether a given customer defaulted
# on their credit card debt, based on a variety of independent variables.

# (1) What is the unit of observation of this dataset?
# An individual person with a credit card. 

# (2) For each variable, guess whether the variable will have a positive or
#     negative effect on the probability of default.
# Student: negative affect if they are one, if you're a student, you're more 
# likely to default
# Balance: if credit balance is high, more likely to default, positive effect.
# Income: If income is high, less likely to default, negative effect. 

# (3) Run a LOGISTIC regression with default as the dependent variable, and 
#     student, balance, and income as independent variables.
mod_logit = glm(default ~ student + balance + income,
                family = binomial(link = 'logit'), data = credit)
summary(mod_logit)

# (4) Examine the summary table from the regression. Can you interpret these
#     estimates in the same way as an OLS regression (yes or no)?
# No, you cannot.

# (5) Examine the signs on the estimates. Do they match with what you guessed
#     in (2) above?
# Some of them were. If they are a student, it is a negative effect so they are
# less likely to default . For balance, it is a positive effect and it is more 
# likely. For income, it is a positive effect and it is more likely. 

# Note: the dependent variable here is default, which takes on two values:
# "No" and "Yes". Does a positive coefficient mean that a customer is MORE
# likely to default, or LESS likely? That is, does R view "Yes" as the "1" 
# case and "No" as the "0" case, or vice-versa? 
# YES IS POSITIVE COEFF--> INC PROB DEFAULT

# The answer can be found by examining the variable in our environment
# window. Expanding the credit dataset by clicking the triangle, we can see
# that default is listed as a "Factor w/ 2 levels, "No", "Yes". When there
# are two possible values of the variable like this, the SECOND ONE LISTED
# will be the "1" case. Since "Yes" is listed second, we know that a positive
# coefficient in our table increases the probability of default being YES,
# that is, of the customer defaulting.

# (6) Examine the p-values. Which variables are statistically significant?
#  variables: student and balance are statistically significant

# (7) Generate a PDP for each of the independent variables in this model.
partial(mod_logit, pred.data = credit, pred.var = 'student', prob = T, plot = T) 
# if they are a student, way below 0.030, if they are not, way above 0.035
partial(mod_logit, pred.data = credit, pred.var = 'balance', prob = T, plot = T) 
# no balance on credit, will not be defaultyin, as balanc inc, prob increases and
# asymptotes.
partial(mod_logit, pred.data = credit, pred.var = 'income', prob = T, plot = T) 
# income looks linear, but y axis is a small range, still stat insignificant 

# (8) Cross-Validation: Split the data into a training and test set.
trainsplit(credit, trainpct = .75, seed = 123)

# (9) Fit a logistic regression using only the training set.
mod_logit = glm(default ~ student + balance + income, 
                family = binomial(link = 'logit'),
                data = credit_train)

# (10) Predict the probability of default using your model, in both the training
#      and test sets.
credit_train[, prob_default_logit := predict(mod_logit, newdata = credit_train, type = 'response')]
credit_test[, prob_default_logit := predict(mod_logit, newdata = credit_test, type = 'response')]

# (11) Round the probability of default to either "Yes" or "No", based on 
#      whether or not it's 50% or higher.
credit_train[, default_pred_logit := ifelse(prob_default_logit >= .5, 'Yes', 'No')]
credit_test[, default_pred_logit := ifelse(prob_default_logit >= .5, 'Yes', 'No')]

# (12) Determine the in sample and out of sample accuracy of your logistic 
#      model (whew!).
Accuracy(credit_train$default, credit_train$default_pred_logit) 
Accuracy(credit_test$default, credit_test$default_pred_logit)
# Accuracy for training set: 0.9734667
# Accuracy for testing set: 0.9732
# they're about the same accuracy wise

# =========== ECON 381/DTAN 300: Data Science for Social Scientists ============

# Thursday Addendum: Please copy paste this to the end of Tuesday's file.

library(data.table)
library(MLmetrics)

# (1) Fit a logistic regression to our credit dataset with default as the 
#     dependent variable and student, balance, and income as independent 
#     variables.

mod_logit = glm(default ~ student + balance + income, data = credit,
                family = binomial(link = 'logit'))
summary(mod_logit)

# (2) Predict the probability of default, naming it prob_default.

credit[, prob_default := predict(mod_logit, newdata = credit, type = 'response')]
# dataset[name of col:= predict(model, newdata= dataset, type = 'response')]
options(scipen = 5)

# (3) Round your predictions to generate "Yes" and "No" predictions, naming the
#     variable default_pred.

credit[, default_pred := ifelse(prob_default >= .5, 'Yes', 'No')]
# to help improve type 2 error: adjust the prob of default to a greater number

# (4) Assess the accuracy of your predictions. How often did your model make
#     the correct prediction for default?

Accuracy(credit$default_pred, credit$default)
# 2 inputs: 1. the prediction we have, 2. the actual dep vari col

# While it may seem like our model is very accurate, this is a bit of an 
# illusion. To see why, let's break down our predictions using the confusion
# matrix.

ConfusionMatrix(credit$default_pred, credit$default)

# (5) According to the confusion matrix, how often did the individual NOT 
#     default on their credit card?
# 9667 individuals 

# (6) For these individuals who did NOT default, how often did our model predict
#     that the would? This is known as a TYPE I ERROR, or a FALSE POSITIVE.
# The model predicted 40 people out of the 9667 would default, which is 
# less than 1% of the time.
(40/9667) * 100 

# (7) How many people in the dataset DID in fact default on their debt?
# 333 people
228+105

# (8) For these people who did default, how often did our model predict that 
#     they would not? This is known as a TYPE II ERROR, or a FALSE NEGATIVE.
# 228 people out of 333 people , which is more than half of the time.
# 105 people out of 333 did default, which is about the third of the time. 

# As you can see, our model's high accuracy comes from correctly predicting non-
# defaults, which constituted most of the cases. But in situations where a 
# default actually occurred, our model only got it right about 1/3rd of the time.

# (9) We can try to improve the situation by changing the threshold probability
#     for predicting a default. Above, we used 50%. Update our variable with 
#     10% as the threshold instead. That is, predict "Yes" for a default if the
#     probability of default was 10% or more according to your model.
credit[, default_pred := ifelse(prob_default >= .1, 'Yes', 'No')]
ConfusionMatrix(credit$default_pred, credit$default)

# (10) Now have a look at the confusion matrix again. How did the occurrence of 
#      type I and type II error change with this new scenario?
# The type II error decreased from 228 cases to 85 cases; however, our type I 
# error got worse increasing from 40 cases to 560 cases. 

# power vs precision with type 1 and 2 errors