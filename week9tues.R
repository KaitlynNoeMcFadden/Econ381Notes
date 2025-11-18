# =========== ECON 381 / DTAN 300: Data Science for Social Scientists ============
# Week 9 Tuesday: Introduction to the Random Forest Model
# Name: Kaitlyn McFadden
# New functions: randomForest()

library(data.table)
library(pdp)
# install.packages('randomForest') # quite a few packages, this one is the simplest one
# disadvantage: comparatively slow
library(randomForest)
options(scipen=5)

# Load the homeprice dataset:
homeprice = fread('https://vincentarelbundock.github.io/Rdatasets/csv/mosaicData/SaratogaHouses.csv', 
                  stringsAsFactors = T)
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/mosaicData/SaratogaHouses.html
homeprice$rownames = NULL  # Drop unnecessary variable

# Load and prepare Titanic dataset:
titanic = na.omit(fread('https://vincentarelbundock.github.io/Rdatasets/csv/carData/TitanicSurvival.csv',
                        stringsAsFactors = T))
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/carData/TitanicSurvival.html

# =============== Part A: Introduction to the Random Forest Model  ================= 
# Random Forest is a widely used machine learning algorithm across many fields.
# In this class, we'll learn how to train a Random Forest model in R and explore 
# its advantages over linear regression.

# To begin, let’s run a standard OLS regression:
# (1) Run an OLS regression using the homeprice dataset with price as the 
#     dependent variable and all other variables as independent variables.
#     Name your model "mod_ols".
mod_ols = lm(price ~., data = homeprice)
summary(mod_ols)

# (2) Now we run a Random Forest model using the same variables:
mod_rf = randomForest(price ~ ., data = homeprice)  # May take a few seconds

# It's that simple! But how do we interpret the results?

# Unlike regression models, calling summary() on a Random Forest model isn't 
# informative:
summary(mod_rf)

# Instead, we use Partial Dependence Plots (PDPs) to interpret the model.
# Let’s compare PDPs for Random Forest and OLS. We'll start with age:
partial(mod_rf, pred.var = 'age', plot = T)
partial(mod_ols, pred.var = 'age', plot = T)

# (2) What patterns do you see in the Random Forest PDP that are absent
#     in the OLS PDP?
# While the OLS PDP shows a decreasing relationship that is linear, the RF PDP
# shows an overall decrease in the relationship with age and price, but with the
# RF you can see the details with the age such as huge drop-offs after a certain
# amount of years or a slight increase in price when it is over 50 years old 
# maybe do to it becoming historical, antique, etc...
# Within the first 50 years, a house loses most of its value, everything needs to
# be repaired because it is not a new house anymore. 

# Now let’s look at bedrooms:
partial(mod_rf, pred.var = 'bedrooms', plot = T)
partial(mod_ols, pred.var = 'bedrooms', plot = T)

# This result helps explain why our original OLS regression showed a negative
# coefficient for 'bedrooms'—though we might expect more bedrooms to increase 
# price; as it turns out, the relationship only holds for larger homes. This 
# highlights the strength of non-linear models like Random Forest.

# (3) Choose another variable and compare the PDPs from both models.
#     What interesting patterns emerge?
partial(mod_rf, pred.var = 'pctCollege', plot = T)
partial(mod_ols, pred.var = 'pctCollege', plot = T)
# With the mod_ols, it is shown to have a decreasing linear relationship.
# With the RF model, it actually kind of looks like the model is overall increasing;
# however, there are 2 spikes around 60% and 40%. This interesting pattern may
# be attributed to differences between neighborhoods. For example, a historic neighborhood
# might have people who have owned a house there for a while who happened to 
# not go to college and people who bought into the neighborhood and happened to 
# go to college. 

# One major advantage of Random Forest is its ability to capture INTERACTIONS
# between variables. An interaction occurs when the effect of one variable 
# depends on the value of another.

# To detect an interaction, specify TWO variables in a PDP. For example:
partial(mod_rf, pred.var = c('age', 'waterfront'), plot = T)

# This shows how the effect of 'age' differs for waterfront vs. non-waterfront homes.

# (4) According to the chart, which homes retain their value better as they age:
#     waterfront or non-waterfront homes?
# Homes with a waterfront retain their values a little better as they age compared to 
# homes without a waterfront. They hold their value better probably because of 
# the location.

# ================= Part B: Random Forest for Classification =================

# Remember that OLS doesn’t work with categorical dependent variables; we use 
# logistic regression instead. But Random Forest works with both continuous and 
# categorical outcomes. Let’s demonstrate this using the Titanic dataset.

# (1) Run a logistic regression where 'survived' is the dependent variable,
#     and 'sex', 'age', and 'passengerClass' are independent variables.
#     Call your model 'mod_logit'.
mod_logit = glm(survived ~ sex + age + passengerClass, data = titanic,
                family = binomial(link = 'logit'))
summary(mod_logit) # summary table isnt as informative, but p-vals still relevant

# (2) Now run a Random Forest model on the same data:
mod_rf = randomForest(survived ~ sex + age + passengerClass, data = titanic)

# Again, summary() is not very informative:
summary(mod_rf)

# Instead, let’s examine PDPs:
partial(mod_rf, pred.var = 'age', plot = T, prob = T)
# with the RF model, doesnt know which class to call, so it shows surviving prob = no
partial(mod_logit, pred.var = 'age', plot = T, prob = T)

# Notice: Random Forest is plotting the probability for survived == "No" by 
# default, so it may look like the opposite pattern from the logistic regression.
# We can fix this by specifying which.class = 2 (i.e., "Yes"):

partial(mod_rf, pred.var = 'age', plot = T, prob = T, which.class = 2)

# As before, we can explore interactions:
partial(mod_rf, pred.var = c('sex', 'age'), plot = T, prob = T, which.class = 2)

# ========== Part C: Homework — Practice with the Random Forest Model ===========

wagedata = fread('https://vincentarelbundock.github.io/Rdatasets/csv/Ecdat/Wages.csv',
                 stringsAsFactors = T)

# Data Prep:
wagedata[, wage := exp(lwage)]   # exp() is the exponential function (e^x)
wagedata$lwage = NULL            # Drop the log of wage
wagedata$rownames = NULL         # Drop rownames variable
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Wages.html

# (1) Run both a Random Forest and an OLS model using wage as the dependent variable
#     and all other variables as independent variables.
mod_ols = lm(wage ~ ., data = wagedata)
summary(mod_ols)

mod_rf = randomForest(wage ~ ., data = wagedata)

# (2) Use PDPs to examine the effect of education on wages with both models.
#     What differences do you observe?
partial(mod_rf, pred.var = 'ed', plot = T) # numerical so no prob = T
partial(mod_ols, pred.var = 'ed', plot = T) # always shows a straight line 
# Both display a relationship positive relationship between education and wage, 
# but the RF model has a nonlinear relationship showing a negative dip 
# around the 5 years mark while the mod_ols is a linear relationship.

# (3) According to the Random Forest PDP, which type of degree appears to have
#     the greatest marginal return?
# some college to BA and higher?
# from class: around the 12-14 mark the slop is the steepest which is
# equivalent to about an Associate's degree

# (4) Choose two other independent variables and generate PDPs using the Random
#     Forest model. Describe an interesting pattern you notice.
partial(mod_rf, pred.var = 'exp', plot = T)
# For years of experience, there is a positive relationship, with some small 
# plateus about every 5 years of experience; however, between 30 - 40 years,
# the wages decrease. 
partial(mod_rf, pred.var = 'wks', plot = T)
# For the weeks worked, around the 25 weeks worked mark, the wages drastically
# decreases and then drastically increases around 40 weeks to 45 weeks, then
# drops again. 

# (5) Choose two variables you believe might interact. Form a hypothesis as to
#     how the effect of one depends on the other:
#     Variable 1: sex
#     Variable 2: experience
#     Hypothesis: Males and females who have similar years of work experience
#                 will make similar wages.
# interaction effect: how one variable changes another variable's relationship
# with wage

# (6) Generate a PDP with both variables under "pred.var".
#     Was your hypothesis supported by the interaction plot?
partial(mod_rf, pred.var = c('sex', 'exp'), plot = T)
# My hypothesis was not supported by the interaction plot. Although the relationship
# for both women and men in regards to experience and wage mirror similar patterns,
# when factoring in sex, the female wages are far lower than males.As far as
# the itneraction between experience and sex, their is very little interaction.
partial(mod_rf, pred.var = c('sex', 'wks'), plot = T)
