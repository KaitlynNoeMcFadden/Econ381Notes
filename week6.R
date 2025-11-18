# =========== ECON 381/DTAN 300: Data Science for Social Scientists ============
# Week 6: Introduction to Regression Analysis
# Name: Kaitlyn McFadden
# New commands: lm(), lm.beta(), partial()

library(data.table)
# install.packages('pdp')
library(pdp) # For partial dependence plots
# install.packages('lm.beta')
library(lm.beta) # For standardized regressions, lm - linear model

options(scipen=5) # Suppress scientific notation; makes regression output easier to read.

# Over the next few classes, we'll learn how to use an OLS regression to model 
# and predict the price of real estate. Let's start by loading up some 
# data, which describes home prices in Saratoga, New York.

homeprice = fread('https://vincentarelbundock.github.io/Rdatasets/csv/mosaicData/SaratogaHouses.csv', 
                  stringsAsFactors = T)

# Data Prep:
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/mosaicData/SaratogaHouses.html
homeprice$rownames = NULL # Drop the rownames variable, which doesn't have any real data in it.

# ======================= Part A: Our First Regression =========================

# Below, we run our first OLS regression, and save the results to "myFirstReg"
myFirstReg = lm(price ~ . , homeprice) # use all variables in dataset = .

# Inside the lm() function, the first argument is the FORMULA we want to fit. 
# In this case, it was "price ~ .", meaning we want price to be the dependent 
# variable, and use ALL other variables as independent variables. The second,
# argument, homeprice, just specifies the name of the dataset.

# Note than a new object called myFirstReg has appears in your environment 
# window (top right). We can now view the results of this regression by using
# the summary command on it.

summary(myFirstReg) # Displays the results from "myFirstReg"

# If we had wanted to manually specify which independent variables to use 
# (instead of including all of them) we would list each desired variable after
# the "~", separated by plus signs:

mySecondReg = lm(price ~ age + rooms + fuel, homeprice)# list of ind vari with +
summary(mySecondReg)

# ================== Part B: Interpreting Regression Output ====================

# Interpreting regression output constitutes filling in the following sentence:

# >>> According to my regression, increasing [independent variable] by one [unit]
# will cause the [dependent variable] to change by [coefficient] [units],
# controlling for the other variables in the model. <<<

# Following along with my lecture slides as I go over this process, then answer
# the questions below.

# (1) Interpret the coefficient on "livingArea". Is this result statistically
# significant at the 95% level?
# According to my regression, increasing the living area of a house by one square
# foot will cause the price of a house to increase by $69.95, controlling for the
# other variables in the model. The result is statistically significant at 
# the 95% level because p-val=2e-16 < 0.05.

# (2) Interpret the coefficient on "bathrooms". Is this result statistically
# significant at the 95% level?
# According to my regression, increasing the bathrooms of a house by one bathroom
# will cause the price of a house to increase by $23112.45, controlling for the
# other variables in the model. The result is statistically significant at 
# the 95% level.

# (3) Interpret the coefficient on "sewerseptic". Is this result statistically
# significant at the 95% level?
# According to my regression, a home with a sceptic sewage system compared
# to a home with out a sewage system will increase the price of the 
# house by $4845.11, controlling for the other variables in the model. 
# The result is not statistically significant at the 95% level.

# (4) Interpret the coefficient on "centralAirYes". Is this result statistically
# significant at the 95% level?
# According to my regression, a home with central air is worth more
# than a house without central air by $9953.09, controlling for the other 
# variables in the model. The result is statistically significant at the 95% level.

# (5) What percent of the variation in home price does our model explain?
# This model explains 65.34% of the variation in home price. 
# look at multiple r squared value
# if low, means there are a lot of other factors involved, but we can still
# be confident in the features we have that are stat sig. 

# ================== Part C: Partial Dependence Plots (PDPs) ===================

# It's possible to easily visualize the results of a regression by using a 
# partial dependence plot (PDP). A PDP shows you how the value of the dependent 
# variable changes as a function of a given independent variable, holding 
# constant the other variables in the dataset. In computing this graph, the 
# computer predicts the value dependent variable using your model while varying
# the independent variable, then averages the result of this procedure across 
# all observations. We'll learn more about making predictions in next week's class.

partial(myFirstReg, pred.var = 'bathrooms', plot = T)
# This plot shows how the price of the home changes as we increase the number of
# bathrooms. Note that the slope of this line is consistent with the estimate
# we obtained earlier (26219.69); in our graph, when the number of bathrooms 
# increases by one, the dependent variable price (yhat) rises by this amount.

partial(myFirstReg, pred.var = 'livingArea', plot = T)

partial(myFirstReg, pred.var = 'fuel', plot = T)
# Here is the PDP for the variable "fuel", a categorical variable which could 
# take on one of three possible values. We can see the gas fuel is associated 
# with the most expensive house, followed by oil, followed by electricity. The 
# gap between gas, oil, and electric fuel again matches what we saw in the 
# summary table.

# ===================== Part D: Standardized Coefficients ======================

# We may wish to know: out of our many independent variables, what is the most 
# important determinant of the price a home. Unfortunately, we can not answer
# this question by examining the regression coefficients alone.

# To see why, note that the estimated coefficient on "bathrooms" is much larger 
# than the corresponding coefficient on livingArea. But this does NOT imply that 
# the number of bathrooms in a house is a more important determinant of its 
# price. Instead, it merely reflects the fact that adding an additional bathroom 
# is a much more significant change to a house than increasing its size by one 
# square foot. Since our independent variables are all measured in different 
# ways, we can not directly compare the size of their coefficients.

# To solve this problem, we can instead employ a STANDARIZED regression using
# the lm.beta() command.

summary(lm.beta(myFirstReg)) # Standardized regression results

# Note that we do not need to write the formula again; instead, we simply call
# lm.beta() on our previously saved regression, then summarize the results.

# In the new output table, the column "standardized" displays the same estimates 
# as before, but given in terms of the standard deviation of each variable.
# For example, the standardized coefficient on age implies that when the age
# of a home increases by one standard deviation, the price of the home will
# fall by 0.038 standard deviations. Unlike our previous estimates, these 
# coefficients can be directly compared with one another.

# (1) According to these standardized estimates, what are the top 3 most 
# important variables for determining the price of a home?
# 1. livingArea, 2.landValue 3. bathrooms
# neg factors: 1. newConstruction

# =============== Part E (Homework/Classwork): Practice This! ==================

wagedata = fread('https://vincentarelbundock.github.io/Rdatasets/csv/Ecdat/Wages.csv',
                 stringsAsFactors = T)
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Wages.html

# Data Prep:
# Annoyingly, this dataset only reports the log wage. Let's get the normal wage 
# by undoing the log:
wagedata[, wage := exp(lwage)] # exp() is the exponential function, or e^x.
wagedata$lwage = NULL # Drop the log of wage (we don't need it anymore).
wagedata$rownames = NULL # Drop the rownames variable like before.

# (1) Run a regression of wage on experience and union
reg = lm(wage ~ exp+union , wagedata)
summary(reg)

# (2) Interpret the coefficient on experience. Is it significant at the 95% level?
# According to my regression, increasing work experience by one year
# will cause the wage of an employee to increase by $8.24, controlling for the
# other variables in the model. The result is statistically significant at 
# the 95% level because p-val=2e-16 < 0.05.

# (3) Interpret the coefficient on union. Is it significant at the 95% level?
# According to my regression, an employees wage being set by a union contract
# will cause the wage of an employee to decrease by $77.71 compared
# to an employee who is not, controlling for the
# other variables in the model. The result is statistically significant at 
# the 95% level.

# (4) Run a new regression, but use all variables in the dataset as independent
#     variables in your regression.
regAllVari = lm(wage ~ ., wagedata)
summary(regAllVari)

# (5) Which of these coefficients are statistically significant at the 95% level?
# Stat sig: exp, wks, bluecol, ind, south, smsa, married, sex, ed, black

# (6) What percent of the total variation in wage can be explained by these
#     variables?
# percent explained of total variation: 31.32%

# (7) Run a standardized regression by calling lm.beta() on the regression you
#     ran in (4). According to the standardized coefficients, which variables are 
#     the top three determinants of a person's wage?
summary(lm.beta(regAllVari))
# top 3 that increase: 1. ed, 2. exp, 3. sex

# (8) Create a categorical variable called "edcat" that describes the worker's 
#     level of education as follows:
#     = "less than HS" if the worker has less than 12 years of education.
#     = "HS" if the worker has exactly 12 years of education
#     = "some college" if the worker has more than 12 years of education but less
#        than 16.
#     = "BA or higher" if the worker has 16 years of education or more.


wagedata[,edcat:= ifelse(ed<12,"less than HS",ifelse(ed==12,"HS",ifelse(ed<16,"some college", "BA or higher")))] 
wagedata[,.(ed, edcat)]

# We'll now rerun our regression using this categorical version of education
# instead of the original "ed" variable. The formula below tells R to use
# all variable EXCEPT "ed". We don't want to include both version of the 
# education variable because it's best to avoid redundant variables inside a 
# regression.

reg_edcat = lm(wage ~ . -ed, data = wagedata)
summary(reg_edcat)

# (9) Note that the regression produces a set of dummy variables, similar to 
#     the "fuel" variable in part A. Why are there only three dummy variables
#     displayed, even though the edcat variable has four possible values?
# R "drops" one dummy variable, in this case the edcat BA or higher column, and 
# uses it as a baseline for the other comparisons. 

# (10) Interpret the coefficient on the HS dummy variable.     
# According to my regression, an employee that only has a HS level of education
# will make $ 279.86 less than employees who have a BA or higher ,
# controlling for the other variables in the model. 


