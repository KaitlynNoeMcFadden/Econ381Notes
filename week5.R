# =========== ECON 381/DTAN 300: Data Science for Social Scientists ============
# Week 5 Tuesday: Bivariate Statistics
# Name: Kaitlyn McFadden
# New commands: ftable(), t.test(), cor()

library(data.table)
library(ggplot2)

affairs = fread('https://raw.githubusercontent.com/eastnile/dataScienceClass/master/affairs.csv')
# Codebook: http://fmwww.bc.edu/ec-p/data/wooldridge/affairs.des
gpa = fread('https://raw.githubusercontent.com/eastnile/dataScienceClass/master/gpa1.csv') 
# Codebook: http://fmwww.bc.edu/ec-p/data/wooldridge/gpa1.des

# This week, we'll learn three tools for how to establish the relationship 
# between pairs of variables in our data. It's important to select the right
# tool for the right occasion.

# ==== Part A: Cross Tabulation with the ftable() and prop.table() commands ====

# Cross tabulation is used when both the dependent and the independent variable
# of interest are CATEGORICAL. For example, suppose we are interested in the
# question: Who has more affairs; men, or women? We can use cross tabulation
# to answer this question:

ftable(affair ~ male, data = affairs)

# Take note of the way this command is written, as many other R command use the
# same syntax. The first part of the command is a FORMULA that gives the 
# DEPENDENT VARIABLE, then the INDEPENDENT variable, separated by a tilde (~).
# The second part of the command simply specifies the name of the dataset we
# are working with.

# Reading the table:
# (1) How many women in the dataset have had an affair?
# 72 women
# (2) How many women in the dataset have NOT had an affair?
# 243 women have not 

# (3) What PERCENT of women in the dataset have had an affair?
# 22.9%
72/(243+72)

# (4) What PERCENT of men in the table have had an affair?
# 27.3%
78/(78+208)

# Instead of calculating the percentages manually, we can use the prop.table
# function to display them automatically.

prop.table( ftable(affair ~ male, data = affairs) , margin = 1)
# Men have slightly more affairs than women.

# This command might look a little complicated, but note that we are simply
# surrounding our original command with prop.table() and adding the option
# margin = 1. Changing the option to margin = 2 will display column percentages
# instead of row percentages. This usually won't be as useful, because it 
# reverses the role of the independent and dependent variables.

# Why don't you try it yourself. Let's use ftable to answer the question: Who 
# has more affairs, people with kids, or people without kids?

# (5) Begin by just using the ftable() command.
ftable(affair ~ kids, data = affairs)

# (6) Now use prob.table() to show the percentages
prop.table( ftable(affair ~ kids, data = affairs) , margin = 1)

# (7) Answer the original question.
# People with kids than more affairs (28.6%) than people without kids (15.8%). 
# orig method was the summary command to get this answer
summary(affairs[kids == 0, affair])
summary(affairs[kids == 1, affair])
# gives same output
# this works because kids and male variables are dummy variables
# prop table/ftable useful for variables that are not dummy

# ================ Part B: Comparison of Means using t.test() ==================

# When the independent variable is CATEGORICAL but the dependent variable is
# CONTINUOUS, it's best to do a COMPARISON OF MEANS. For example, suppose we 
# want to know the relationship between alcohol consumption and greek life. We
# could simply compare the MEAN of the alcohol variable between those who 
# participate in greek life and those who don't. 

# We've already seen how to do this in two ways. First, with the summary() 
# command:
summary(gpa[greek == 0, alcohol])
summary(gpa[greek == 1, alcohol])

# And, more recently, with data aggregation:
gpa[, .( avg_drinks = mean(alcohol) ), by = greek]

# But neither of these methods gives us a measure of STATISTICAL SIGNIFICANCE.
# Let me show you a third way that does:
t.test(alcohol ~ greek, data = gpa)

# There are two main things to pay attention to in this output. The first is
# the the means in groups 0 and 1; these are the figures that we obtained
# previously. But this command also reports a P-VALUE, which tells us whether
# the observed difference in means is STATISTICALLY SIGNIFICANT. When it comes
# to p-values, LOWER IS BETTER. A p-value of less THAN 0.05 indicates that the
# difference in means is significant at the 95% confidence level. See my slides 
# for a more in depth discussion of what this means.

# (8) Use the t-test to answer this question: Who gets better grades, those who 
# are in greek life, or those who are not? Determine if the difference is 
# statistically significant.
t.test(colGPA ~ greek, data = gpa)
# Those who are in greek life have higher GPAs. The difference is not statistically 
# significant with p-val = 0.3533 > 0.05

# Note that the T-test can only be applied when the independent variable is
# binary; that is, when there are only two groups in question. If there are 
# multiple groups which you wish to compare, you can do use ANOVA or
# regression analysis.

# ==== Part C: Correlation Coefficient: Scatterplots and the cor() command =====

# If the independent and the dependent variable are both continuous, we can 
# use scatterplots and the correlation coefficient to assess their relationship.

# Suppose we want to understand the relationship between high-school and college
# GPA in our data. Let's begin by scattering these two variables against one 
# another.

ggplot(gpa) + geom_point(aes(x = hsGPA, y = ACT))

# Note that here, we plot our dependent variable on the y-axis, and the
# independent variable on the x-axis. From the plot, we can see an upward 
# trend in the data. This means that a higher GPA in high school is also 
# associated with a higher GPA in college.

# We can quantify the strength of this relationship using the CORRELATION 
# COEFFICIENT.

cor(x = gpa$hsGPA, y = gpa$colGPA)

# This coefficient ranges from -1 to 1; the greater the correlation
# coefficient in absolute value, the stronger the linear relationship between 
# them. Please see my slides for a more detailed explanation of this statistic.


# ================= Part D: Practice With Bivariate Statistics =================

# I'd like you to use EACH of the three techniques on a pair of variables; you
# may use either of the datasets we considered above. For each technique, I'd
# like you to (1) pick a pair of variables that suites the technique in
# question, (2) make a hypothesis as to how the variables are related, and
# (3) test your hypothesis using the technique.

# ---- Technique 1: Cross Tabulation ----
# Dependent Variable: The amount of years married  
# Independent Variable: affair
# Hypothesis: Years married will decrease the chances of an affair
# Test Your Hypothesis:
ftable(affair ~ yrsmarr, data = affairs)
prop.table(ftable(affair ~ yrsmarr, data = affairs),margin = 1)
# Was your hypothesis confirmed? No, the greater the number of years married
# appears to increase the number of affaisr.

# ---- Technique 2: Comparison of Means (T-test) ----
# Dependent Variable:religion
# Independent Variable: affair
# Hypothesis: People who have had affairs are less religious. 
# Test Your Hypothesis:
t.test( relig  ~ affair, data = affairs)
# Was your hypothesis confirmed at the 95% confidence level?
# Yes, people who have had affairs are slightly less religious on average than
# those who are not. This mean is statistically significant, p-val = 0.001568.

# ---- Technique 2: Scatterplot/Correlation Coefficient ----
# Dependent Variable: ACT 
# Independent Variable: hsGPA 
# Hypothesis: a higher hsGPA would have high ACT Scores
# Scatterplot:
ggplot(gpa) + geom_point(aes(x = hsGPA, y = ACT))
# Correlation Coefficient: 0.3458056
cor(x = gpa$hsGPA, y = gpa$ACT)
# Was your hypothesis confirmed? Although the scatter plot does follow a slight
# positive, linear trend, r = 0.3458056 which is a low correlation. I 
# do not think that my hypothesis is confirmed. 




