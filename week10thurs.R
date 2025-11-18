# =========== ECON 381/DTAN 300: Data Science for Social Scientists ============
# Week 11 Thursday: Introduction to Artifical Neural Networks
# Name: Kaitlyn McFadden
# New commands: neuralnet(), prepNNdata, unscale()

library(data.table)
# install.packages('neuralnet')
library(neuralnet) # R Package for fitting and using ANNs
library(MLmetrics)
library(pdp)
source('NeuralNetTools.R') # Tools I wrote to simplify working with ANNs, place into your class

homeprice = na.omit(fread('https://vincentarelbundock.github.io/Rdatasets/csv/mosaicData/SaratogaHouses.csv', 
                          stringsAsFactors = T))
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/mosaicData/SaratogaHouses.html
homeprice$rownames = NULL
titanic = na.omit(fread('https://vincentarelbundock.github.io/Rdatasets/csv/carData/TitanicSurvival.csv',
                        stringsAsFactors = T))
titanic$rownames = NULL
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/carData/TitanicSurvival.html

# ===================== Part A: Training Your First ANN ========================
# Artificial Neural Networks (ANNs) are a powerful machine learning algorithm
# inspired by the workings of the human brain itself. These models are behind 
# ChatGPT and other generative AI services that allow computers to speak human
# languages, recognize and create images and videos, and perform a myriad of 
# other tasks that only a decade ago would have been considered impossible for
# computers to do.

# But don't worry, you don't have to be an engineer at OpenAI just to use a 
# neural network. We're gonna train one up in R right now!

# (1) The data that goes into an ANN needs to be very clean. The function 
# prepNNdata() executes a number of steps in order to make our data ready for 
# training. In particular, it:

#   - Converts all factor variables into separate dummy variables
#   - Scales each continuous variable to lie between zero and one.
#   - Gets rid of any weird punctuation in the variable names
#   - Saves two values in memory, "maxs" and "mins". We'll use these later 
#     when we are making predictions.

homeprice_prepped = prepNNdata(homeprice)

# With the data prepared, let's train our ANN! This will take awhile to run.
set.seed(123) # Run this each time so we get the same results
mod_nn = neuralnet(price ~ ., data = homeprice_prepped, hidden = c(6, 3), #hidden layer 6 then 3
                   act.fct = 'tanh')

# Let's break down this command:
#   - As before, we start off with a formula that specifies our dependent and
#     independent variables, followed by the name of the dataset.
#   - hidden = c(6,6) is a hyperparameter that defines the structure of the 
#     neural network, specifying many hidden layers we want in our ANN. More
#     on this later.
#   - act.fct = 'tanh' tells R to use the hyperbolic tangent as our neural 
#     network's activation function. More on this later.

# Now that we have our neural network trained, let's actually have a look at it.
plot(mod_nn)

# I'll talk a lot more about this plot in class. Answer these questions as we
# move through the lecture:

# (1) The circles in the diagram represent individual _____.
# neurons

# (2) The initial layer of neurons is called the _____.
# input layer

# (3) The layers between the input and output layer are called the _____.
# hidden layers

# (4) The numbers written along each black arrow are called _____.
# weights

# (5) The blue numbers and arrows are known as _____.
# biases

# As with the random forest model, we can use a PDP to examine the effect of a 
# given independent variable.
partial(mod_nn, pred.var = 'age', plot = T) # Ignore the warning about "type could not be determined"
# Note that our variables in this PDP are still scaled between zero and one. 

# Finally, let's use our ANN to make some predictions:
homeprice_prepped[, price_pred := predict(mod_nn, newdata = homeprice_prepped)]

# Note that these predictions are also still scaled between zero and one.
# We can use the unscale() function to get them back to their original units.
# To do this, we need to tell specify the original minimum and maximum price,
# which we can find in the "maxs" and "mins" objects we saved earlier.

maxs # Shows the saved maxs
mins # Shows the saved mins
homeprice_prepped[, price := unscale(price, min = 5000, max = 775000)] # Unscale original price
homeprice_prepped[, price_pred := unscale(price_pred, min = 5000, max = 775000)] # Unscale predicted price

# Finally, we can check the accuracy of our prediction using the MAPE
MAPE(homeprice_prepped$price_pred, homeprice_prepped$price)

# ============= Part B: ANNs with Categorical Dependent Variables ==============
# ANNs can also be used to model categorical dependent variables, albeit with
# a few changes. Let's use our titanic dataset as an example. As before, we
# begin by calling prepNNdata to clean and rescale our data.
titanic_prepped = prepNNdata(titanic)

# Now to train our ANN:
set.seed(123) # Run this each time so we get the same results
mod_nn = neuralnet(survivedyes ~ ., data = titanic_prepped, hidden = c(8, 4), 
                   linear.output = F, act.fct = 'logistic')
plot(mod_nn)

# For a categorical dependent variable, we make a few additional changes:
# - We set act.fct = "logistic"
# - We set linear.output equal to false

# We'll talk in more depth about these options next class, but they ensure that 
# the final output of our neural network lie between zero and one, consistent
# with predicting the probability of survival. Since there only a handful of 
# independent variables, I've also chosen to use a larger number of neurons in
# the first hidden layer, in order to capture interactions within the data. 

# Now that our model is trained, we can once again use a PDP to visualize our
# effects:
partial(mod_nn, pred.var = 'age', plot = T, prob = T, which.class = 2) 

# As before, we can use our fitted model to make predictions:
titanic_prepped[, survived_prob := predict(mod_nn, newdata = titanic_prepped)]
titanic_prepped[, survivedyes_pred := ifelse(survived_prob >= .5, 1, 0)]

# Unlike with price in the homeprice dataset, there is no need to unscale 
# our survival probability, since it already lies between zero and one. As
# with logistic regression, we round these probabilities in order to match 
# our original "survivedyes" variable, and check them with the Accuracy() 
# function
Accuracy(titanic_prepped$survivedyes, titanic_prepped$survivedyes_pred)

# ====================== Part C: Practice Using an ANN =========================

wagedata = fread('https://vincentarelbundock.github.io/Rdatasets/csv/Ecdat/Wages.csv',
                 stringsAsFactors = T)
# Data Prep:
wagedata[, wage := exp(lwage)]   # exp() is the exponential function (e^x)
wagedata$lwage = NULL            # Drop the log of wage
wagedata$rownames = NULL         # Drop rownames variable
# Codebook: https://vincentarelbundock.github.io/Rdatasets/doc/Ecdat/Wages.html

# (1) Use the prepNNfunction to prepare our data, and save it as wagedata_prepped.
wagedata_prepped = prepNNdata(wagedata)

# (2) Train an ANN on our data, using 2 hidden layers each with 3 neurons. 
#     Use the hyperbolic tangent as the activation function since our dependent
#     variable is continuous, similar to the homeprice dataset above. Don't
#     forget to set the random see to 123 so we all get the same results.
set.seed(123)
mod_nn = neuralnet(wage ~ ., data = wagedata_prepped, hidden = c(3, 3), 
                   act.fct = 'tanh')

# (3) Plot your neural network.
plot(mod_nn)

# (4) Generate a PDP with experience as your independent variable.
partial(mod_nn, pred.var = 'exp', plot = T, prob = T) 

# (5) Use your neural network to predict the wage in your dataset.
wagedata_prepped[, wage_pred := predict(mod_nn, newdata = wagedata_prepped)]

# (6) Unscale both the real wage and the predicted wage so they no longer lie
#     between zero and one.
maxs # Shows the saved maxs
mins # Shows the saved mins
wagedata_prepped[, wage := unscale(wage, min = 99.99998 , max = 5100.021 )] # Unscale original price
wagedata_prepped[, wage_pred := unscale(wage_pred, min = 99.99998 , max = 5100.021 )] # Unscale predicted price

# (7) Calculate the MAPE of your predictions.
MAPE(wagedata_prepped$wage_pred, wagedata_prepped$wage)

# =================== Addendum: Inside Your Neural Network =====================

# ----[1] How Your Neural Network Generates Predictions ----
# Last class, I compared an ANN to an army, with layers of neurons that
# synthesize information before "reporting" to the next layer. Let's have a look
# at how this happens, quantitatively. To begin, we'll train a very simple
# neural network with only an input and output layer.

homeprice = na.omit(fread('https://vincentarelbundock.github.io/Rdatasets/csv/mosaicData/SaratogaHouses.csv',
                          stringsAsFactors = T))
homeprice$rownames=NULL
homeprice_prepped = prepNNdata(homeprice)

set.seed(123)
mod_nn = neuralnet(price ~ lotSize + age, data = homeprice_prepped, hidden = 0,
                   act.fct = 'tanh', linear.output = T) # simplified NN
plot(mod_nn)

# Now let's use this super simple ANN to predict the price of a home.
homeprice_prepped[, price_pred := predict(mod_nn, newdata = homeprice_prepped)]

# How does the computer generate this prediction? Follow along with my lecture
# and answer the following questions:

# (1) First, each neuron takes a ______ of its inputs (its inputs being the
# signal from the neurons which are connected to it).
# weighted sum 

# (2) Next, the neuron applies the _______ to this weighted sum.
# bias and an activation function

# (3) The neuron then passes the result to _______.
# the next neurons in the next layer or the output neuron.

# The situation in a larger neural network is merely a repeated version of this
# smaller ANN, which each neuron merging the signals that it receives before
# passing its result down the line.

# ----[2] How Your Neural Network Is Trained ----

# Let's return to our more complicated neural network, and get a sense of how
# the network is trained. We'll begin by turning on an option called "lifesign",
# which makes the computer give more information about each step in the training
# process.

set.seed(123) # Run this each time so we get the same results
mod_nn = neuralnet(price ~ ., data = homeprice_prepped, hidden = c(6, 3),
                   act.fct = 'tanh', lifesign = 'full')

# You should see the computer printing a value called "min thresh" every 1000
# training steps. Training will continue until this "min thresh" value falls
# below the training threshold, by default set to 0.01 (this value can be
# modified by setting the threshold option inside the neuralnet function).

# This "min thresh" refers to the derivative (or more precisely, the gradient)
# of the ERROR FUNCTION; the ERROR FUNCTION is simply the size of your
# prediction error expressed as a function of the weights in your ANN. The
# goal of the computer is to minimize the error function by tweaking each
# weight in succession.

# Follow along in my lecture as I discuss this process in greater detail.





