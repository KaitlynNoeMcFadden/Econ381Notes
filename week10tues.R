# =========== ECON 381/DTAN 300: Data Science for Social Scientists ============
# Week 10 Tuesday: Variable Importance in the Random Forest Model
# Name: Kaitlyn McFadden 
# New commands: varImpPlot(), min_depth_distribution(), plot_min_depth_distribution()
library(lm.beta)
library(data.table)
library(MLmetrics)
library(randomForest)
# install.packages('randomForestExplainer')
library(randomForestExplainer) # For variable importance via. minimal depth

homeprice = fread('https://vincentarelbundock.github.io/Rdatasets/csv/mosaicData/SaratogaHouses.csv', 
                  stringsAsFactors = T) 
homeprice$rownames = NULL

# ============ Part A: Hyperparameters of the Random Forest Model ==============

# Now that we understand decision trees better, let's have a second look at the
# RF model. Inside the documentation of the randomForest function, we can see 
# the HYPERPARAMETERS of the model.

help(randomForest) # Pulls up the documentation. 

# There's quite a few options here. Let's go over a few of the important ones:

# > ntree: The number of trees that you want in your forest.

# > mtry/samplesize:
# These parameters are related to bagging, the process by which the model 
# randomly varies each tree as it generates the forest. mtry controls the 
# bagging of variables; when creating a new decision tree, the computer will 
# choose from a random subset of the independent variables instead of all of 
# them. sampsize controls the bagging of data; only a subset of the data is used 
# to fit each tree.

# > nodesize/maxnodes: Can be used to control the complexity of the individual
# trees, in a manner similar to "minsplit" and "maxdepth" parameters in rpart(). 
# Setting a smaller nodesize causes more complex trees to be grown (similar to
# the 'cp' parameter in rpart), while setting a smaller maxnodes limits the 
# complexity of the trees.

# To tweak these options, we just include them into our command; for example:
set.seed(123) # We set a random seed so we all get the same result
mod_rf = randomForest(price ~ ., data = homeprice, nodesize = 10) 
# 10 gives way more complicated tree, 1000 gives less complicated 

# We can view a single tree in our forest in text form by using the getTree() 
# command.
getTree(mod_rf, 1) # View first tree (out of 100) # gives text form of tree

# Note that if we increase the nodesize to a higher value, we'll draw a more 
# complex looking tree.

# =============== Part B: Variable Importance in Random Forest =================

# When investigating a dataset, we are often interested in identifying the 
# independent variables which have the greatest effect on our outcome. With 
# OLS, we did this using a standardized regression (lm.beta). To establish 
# variable importance with random forest, there are two main approaches.

# Review: fit a standardized regression to our data. What are the most
# important variables in determining the price of a home according to this 
# method?
options(scipen = 5)
mod_ols = lm(price ~ ., data = homeprice)
summary(mod_ols)

summary(lm.beta(mod_ols)) # gives standarized coefficients fof regression
# most important: livingArea, landValue

# ----[1] Importance by Omission ----

# This method systematically excludes each independent variable from our model 
# and measures the ensuing fall in accuracy. The less accurate our predictions
# when a variable is removed, the most important that variable must be.

# To use this method, include the option "importance = T" when we're fitting
# the model.

# importance = T for this to work, ntree for it running faster
mod_rf = randomForest(price ~ ., homeprice, importance = T, ntree = 100, seed = 123)
varImpPlot(mod_rf) # Graph the importance of each variable
# graph on left is showing landValue, right is showing livingArea
# method of omission: like an orchestra, if you ask lead violin not to play,
# the song will sound different 
# model is running once with every single vari, then runs again and picks vari 
# to omit

# 2 different ways of doing omission
# the 2 different graphs are 2 different methods: left = root MSE 
# right = gini impurity

# I've set the number of trees equal to 100 (the default is 500) in order to 
# speed up this command, which takes longer to execute because the computer
# is re-running the model many times, excluding a given independent variable
# and noting the drop in accuracy.

# The results can be seen in the graph resulting from varImpPlot, with slightly 
# different metrics for measuring the accuracy drop.

# According to these metrics, what are the two most important variables in 
# determining the price of a home?
# landValue and livingArea

# ----[2] Minimal Depth ----
# Another way to quantify the importance of a variable is to measure where the
# variable usually appears in a decision tree. The closer a variable is to the 
# root node, the bigger the role it plays. The distance between the first node
# at which a variable appears and the root node is known as the minimal depth. 
# The two commands below, from the randomForestExplainer package, shows you how 
# the minimal depth of a given independent variable is distributed across the
# entire forest.

min_depth_table = min_depth_distribution(mod_rf) # Takes awhile to run
plot_min_depth_distribution(min_depth_table)

# Which variable is the most important, according to this method?
# livingArea followed by landValue

# ======================== Part C: Classwork/Homework ========================== 

wvs = na.omit(fread('https://vincentarelbundock.github.io/Rdatasets/csv/stevedata/wvs_usa_abortion.csv',
                    stringsAsFactors = T))
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/stevedata/wvs_usa_abortion.html
wvs$rownames = NULL
wvs$wvsccode = NULL # Same for every obs so drop it
wvs$wave = NULL # Redundant with the year variable 

# Our homework this week uses data from the World Values Survey (WVS), an
# annual study conducted across almost 100 countries that asks people about 
# their views and beliefs regarding a wide range of social, political, and 
# cultural issues.

# This slice of the data was used by researchers to study attitudes towards 
# abortion, but could also be used to examine a number of other interesting
# questions about politics and culture in the United States.

# I'd like us to study this dataset as a class, with each group focusing
# on a different DEPENDENT variable:

# > Child Autonomy Index #MINE cai
# > Trust Most People
# > God Is Important
# > Justifiability of Abortion
# > National Pride

# With your DEPENDENT variable in hand, I'd like you to conduct the following
# analyses:

# (1) Run an OLS regression on your dependent variable using all other variables
#     as independent variables.
mod_ols = lm(cai ~ ., data = wvs)
summary(mod_ols)

# (2) Examine your estimates. Which variables are statistically significant?
# aj, age, collegeed,ideology, postma4, godimportant, respectauthority

# (3) Try to find at least one variable whose effect (positive or negative)
# isn't what you would have expected.
# female: I think this is saying that if the respondent is female the 
# child autonomy will increase by 0.05 compared to the male baseline.
# I would have thought the females would be more protective of a child
# and there body autonomy. 

# (4) Use a standardized regression to determine which variables are most
#     important in determining your dependent variable.
summary(lm.beta(mod_ols))
# top 5: godimportant, aj, respectauthority, ideology, postma4 

# (5) Run a random forest model on your dependent variable, using the same
#     independent variables as your OLS regression.
mod_rf = randomForest(cai ~ ., wvs, importance = T, ntree = 100) 
varImpPlot(mod_rf)

# (6) Determine the most important independent variable, according to RF, using 
#     the method of variable omission.
# godimportant is 1st and 2nd in the varImpPlot

# (7) Determine the most important independent variable, according to RF, using 
#      the method of minimal depth.
min_depth_table = min_depth_distribution(mod_rf) # Takes awhile to run
plot_min_depth_distribution(min_depth_table)
# godimportant

# (8) Are the most important variables consistent between these three methods 
#     (standardized regression, and the 2 RF methods)?
# godimportant is almost consistently first for all the methods. 
# I would say the second most consistent variable would be aj

