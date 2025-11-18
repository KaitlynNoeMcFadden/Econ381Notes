# =========== ECON 381/DTAN 300: Data Science for Social Scientists ============
# ECON 381: Data Science for Social Scientists
# Week 9, Thursday, Decision Trees
# Name: Kaitlyn McFadden 

library(data.table)
library(MLmetrics) # For the MAPE and Accuracy functions
library(trainsplit) # For splitting the data into train/test
library(pdp)
# install.packages('rpart') # for decision trees
library(rpart)
# install.packages('rpart.plot')
library(rpart.plot)

# =========================== Part A: Decision Trees ===========================

# In this lesson we'll learn about the DECISION TREES that comprise a random
# forest model. A decision tree organizes your data based on a series of 
# yes/no questions related to your independent variables. Let's fit a decision
# tree now, and see how it works.

titanic = na.omit(fread('https://vincentarelbundock.github.io/Rdatasets/csv/carData/TitanicSurvival.csv', stringsAsFactors = T))
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/carData/TitanicSurvival.html

# We'll work with the Titanic dataset, which we last saw when we examined 
# logistic regression. Recall that we're interested in a person's probability
# of surviving the Titanic, based on sex, age, and class. Let's model this 
# situation using a decision tree.

mod_tree = rpart(survived ~ sex + age + passengerClass, data = titanic)

# Calling summary on the model shows us the decision tree in text form, which
# is hard to interpret. To actually draw the tree, we use rpart.plot().
summary(mod_tree) # Your decision tree in text form
rpart.plot(mod_tree) # Your decision tree in visual form

# To help us understand this diagram, let's make some predictions using the
# model, then step through the decision tree to see how the computer arrived at 
# those predictions.
# type = class: gives the prediction, without it gives the prob!!!
titanic[, survived_pred := predict(mod_tree, newdata = titanic, type = 'class')]
head(titanic)

# Note: if we don't use the option type = 'class', the computer will give us a
# probability of survival, rather than a definite prediction of whether or not 
# the passenger survived (similar to using predict with a logistic regression).

# Follow along with the lecture as I fill in a few more details about these
# trees. Then, answer the following questions:

# (1) What is the name for the nodes at the very bottom of the tree?
# leaf nodes

# (2) What do the three numbers inside the bubbles in the diagram mean?
# first: is the prediction, second: the probability if you survive, 
# third: percent out of all observations in dataset that fall into this category

# (3) Fill in the blank: when drawing the tree, the computer splits the data so
# as the maximize the ______ at each node.
#  gini purity
# minimize the gini impurity?
# the goal is to get one of all same type, 0 or 1 

# =================== Part B: Tweaking the Hyperparameters =====================
# In the context of machine learning, a HYPERPARAMETER is just an option of the
# model that we can tweak in order to fine tune the training process. For our 
# decision tree model, there are four hyperparameters that we can adjust. 

# (1) cp (complexity parameter): Governs how "lush" we want to grow the tree.
#     A LOWER cp yields a more complex tree with more nodes and splits.
#     Default value: 0.01

# (2) Minsplit: Sets the minimum number of observations in a node before
#     attempting a split. A LOWER value yields a more complex tree.
#     Default value: 20

# (3) Minbucket: Sets the minimum number of observations in the terminal nodes
#     of the tree. A LOWER value yields a more complex tree.
#     Default value: minsplit/3

# (4) max depth: Sets the maximum number of total splits in the tree.
#     a HIGHER value leads to a lusher tree.
#     Default value: 30

# You can read more about these hyper-parameters in the help file for rpart:
help(rpart) # takes you to help, same for line below
help(rpart.control)

# For example, let's try varying the "cp" parameter:
mod_tree = rpart(survived ~ sex + age + passengerClass, data = titanic,
                 control = rpart.control(cp = 0.1)) 
rpart.plot(mod_tree) # Larger value of cp leads to a simpler tree.

mod_tree = rpart(survived ~ sex + age + passengerClass, data = titanic,
                 control = rpart.control(cp = 0.001)) 
rpart.plot(mod_tree) # Smaller value of cp leads to more complex tree.

# This more complicated tree might be overdoing it; we can use the other 
# parameters to limit the size of the tree. For example, if we set maxdepth = 5, 
# the tree is limited to only having five levels or less:
mod_tree = rpart(survived ~ sex + age + passengerClass, data = titanic,
                 control = rpart.control(cp = 0.001, maxdepth = 5)) 
rpart.plot(mod_tree)


# ========================= Part C: Tree vs. Forest ============================
# You might be wondering why a random forest is necessary when a single decision
# tree already seems like a pretty good model. The answer is that these decision 
# trees are not very stable; a small change to the underlying data can lead to a
# completely different tree being drawn.

# As an example, let's use trainsplit() to randomly exclude 20% of our 
# observations, then fit the decision tree again.

trainsplit(titanic, trainpct = 0.8)
mod_tree = rpart(survived ~ sex + age + passengerClass, data = titanic_train)
rpart.plot(mod_tree) 

# If we don't set a random seed, the computer will reselect a different 80% of 
# our data to go into the training set. Running this code multiple times, we'll 
# see that the computer often draws a very different tree, even though most of 
# our data remains the same.

# Another issue with decision trees is that the predictions of the tree can 
# vary greatly despite small changes in a given independent variable. This can 
# be seen when we draw a PDP for this model; as you can see, the probability of
# survival jumps around a lot with age.
partial(mod_tree, pred.var = 'age', plot = T, prob = T, which.class = 2)

# Reminder: We use which.class = 2 since "Yes" is the second level of the 
# survived factor variable.

# Why do you think that our PDP jumps around so much?
# Decision trees are less cohesive because of the splitting into categories
# resulting into very different results. 

# In the random forest model, we overcome both of these issues by creating many
# trees, all of which are slightly different, and using the average of their
# predictions. This leads predictions which vary more smoothly, and are both more
# accurate and more consistent.

# ========================= Part D: (Finish for HW) ============================

# Finally, let's cross-validate this model, to see how accurate it is.
# (1) Split the data into training and test sets:
trainsplit(titanic, trainpct = 0.75, seed = 123)

# (2) Fit a decision tree on the TRAINING set only, leaving the hyperparameters
# at their default values.
mod_tree = rpart(survived ~ sex + age + passengerClass, data = titanic_train)

# (3) Create your in sample and out of sample predictions.
titanic_train[, survived_pred := predict(mod_tree, newdata = titanic_train, 
                                         type = 'class')]
head(titanic_train)
titanic_test[, survived_pred := predict(mod_tree, newdata = titanic_test, 
                                         type = 'class')]
head(titanic_test)

# (4) Compute the in and out of sample accuracy of your model.
Accuracy(titanic_train$survived, titanic_train$survived_pred) 
Accuracy(titanic_test$survived, titanic_test$survived_pred)


