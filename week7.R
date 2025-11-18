# =========== ECON 381/DTAN 300: Data Science for Social Scientists ============
# Week 7: Making Predictions with Regression Analysis
# Name: Kaitlyn McFadden
# New commands: predict(), trainsplit(), MAPE()

library(data.table)
# install.packages('trainsplit')
library(trainsplit) # Splits a datset into training and test sets
# install.packages('MLmetrics')
library(MLmetrics) # For MAPE and accuracy functions
options(scipen=5) # Suppress scientific notation

homeprice = fread('https://vincentarelbundock.github.io/Rdatasets/csv/mosaicData/SaratogaHouses.csv', 
                  stringsAsFactors = T)
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/mosaicData/SaratogaHouses.html
homeprice$rownames = NULL # Drop the unneeded rownames variable

# ======================= Part A: The Predict() Command ========================
# One of the most powerful things about statistical modeling is that it enables
# us to make predictions about the dependent variable, even for cases that our
# model has never seen. To see how, let's do an activity where we imagine our
# dream home, then see how much this house would cost according to the model
# we used last week.

# (1) Let's begin by fitting a regression data on our model.
mod_ols = lm(price ~ ., data = homeprice)
summary(mod_ols)

# (2) Next, navigate here with your group:
# https://docs.google.com/spreadsheets/d/1jRJ7PndaPhdZQIy7EdSYKsl_gx76mLpFSzieZWYfiRc/edit?usp=sharing
# Decide on what features you would your like your dream home to have. Note that 
# the variables in this sheet must match the variables in our regression model!

# (3) In google sheets, go to file > download > Comma Separated Values (.csv) 
# to download the data  as a .csv file. A .csv file is usually the most
# convenient way to to import data into R.

# (4) In RStudio, go to file > Import Dataset > From Text (base)
# Select your file and choose open; you'll see a window showing a preview of the
# the dataset. You can leave most of the options here as is, but make sure you
# check "strings as factors" and change the name of the dataset to something 
# easier to type, such as "dreamhome". You should see your imported dataset 
# appear in the environment tab.

# (5) By default, R will import this dataset as a dataframe, but we want
# to convert it into a data.table before working with it.
dreamhome = as.data.table(dreamhome)

# (6) Finally, let's use the predict() command to see how much our dream homes
# will cost:
dreamhome[, price_pred := predict(mod_ols, newdata = dreamhome)]

# Breaking down this command:
# - The predict() function takes two inputs, the name of the model, followed by 
# the new data for which we'd like to make our predictions.
# - The rest of the command tells R to put our predictions inside the 
# dreamhome dataset under new variable called "price_pred".

# (7) Examine the predicted results. How much would your group's dream home
# cost?
# Our dream home is $ 443268.8

# (8) You might be wondering how the model calculates these predictions. The 
# short answer is that it uses the estimated coefficients which appear in the
# summary table. See my slides for a longer explanation.

# ============= Part B: Checking our Model with Cross-Validation ===============

# The predict() command can also be used to check the performance of our model 
# using a process called CROSS-VALIDATION. To do so, we set aside a portion of
# our data prior to running our regression and use this TEST SET to assess
# the accuracy of our model's predictions. Let's see how.

# (1) To begin, we use the trainsplit() function to divide out dataset into a 
# TRAINING SET and a TEST SET.

trainsplit(homeprice, trainpct = .75, seed = 123)

# This command randomly assigns 75% of the observations in our homeprice dataset
# into homeprice_train, and the remaining observations into homeprice_test. The
# argument seed = 123 ensures we all obtain the same result; if we had each used 
# a different seed (or not specified the seed at all), a different 75% would be 
# assigned to each of our training sets.

# (2) Next, we fit our model using data only from the TRAINING SET.
mod_ols = lm(price ~ ., data = homeprice_train)

# (3) Next, we use this model to make predictions, both in our TRAINING SET and
# in our TEST SET.
homeprice_test[, price_pred := predict(mod_ols, newdata = homeprice_test)]
homeprice_train[, price_pred := predict(mod_ols, newdata = homeprice_train)]

# In doing so, we use our model to make predictions on both data that it has seen
# before, and on data that it has never seen.

# (4) Finally, we check the accuracy of our two predictions by calculating the
# mean absolute percent error (MAPE).

MAPE(homeprice_train$price, homeprice_train$price_pred) # In sample MAPE
MAPE(homeprice_test$price, homeprice_test$price_pred) # Out of sample MAPE

# The second one of these numbers is more important; it tells us that on
# average, our predicted price differs from the real price by 20.48%, even
# when we use the model to predict the price of homes that it has never
# before seen. The first number tells us that the model does slightly better
# when used on data that it has seen before, with an average error of only 
# 20.06%.

# ================== Part C: Practice with Cross Validation ====================

wagedata = fread('https://vincentarelbundock.github.io/Rdatasets/csv/Ecdat/Wages.csv',
                 stringsAsFactors = T)
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Wages.html
# Data Prep:
wagedata[, wage := exp(lwage)] # Use exp() to recover the real wage
wagedata[, lwage := NULL] # Drop the log of wage


# (1) Using the code above as an example, split the data into a test and 
# training set. Put 70% of the data into the training set.
trainsplit(wagedata, trainpct = .70, seed = 123)

# (2) Run a regression with WAGE as the dependent variable, and every
# other variable as the independent variable.
mod_ols = lm(wage ~ ., data = wagedata_train)

# (3) Review: Interpret the coefficient on EDUCATION
summary(mod_ols)
# According to my regression, an employee that has some level of education
# will make $51 more than employees who do not have any education,
# controlling for the other variables in the model.

# (4) Predict wage for both the TRAINING and TEST SET
wagedata_test[, wage_pred := predict(mod_ols, newdata = wagedata_test)]
wagedata_train[, wage_pred := predict(mod_ols, newdata = wagedata_train)]

# (5) Determine both in sample and out of sample MAPE of your predictions.
MAPE(wagedata_train$wage, wagedata_train$wage_pred) 
MAPE(wagedata_test$wage, wagedata_test$wage_pred)
# in sample prediction: train data 0.2924853
# in sample prediction: test data 0.2979476