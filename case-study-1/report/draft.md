# Case Study 1 report draft

Only the parts that don't depend on the final model are written. Text in
[brackets] is a note to us, not report text.

---

## 1. Introduction

The goal of this case study was to build a personalized spam filter for one
email recipient. Each email has already been reduced to 30 features, where
each feature is the fraction of words in the email that match a particular
word. We do not know which words these are. About 20% of the feature values
are missing and are marked as -1. We started with 1,500 labeled emails
(spamTrain1) and received a second set of 1,500 (spamTrain2) after the
pre-submission, so our final classifier is trained on 3,000 emails.

The classifier is graded on a held-out test set using two metrics: the area
under the ROC curve (AUC) and the true positive rate when the false positive
rate is 1% (TPR at 1% FPR). The second metric matters a lot for a spam filter.
It asks how much spam we can catch while letting at most 1 in 100 real emails
get sent to the spam folder.

[Final sentence summarizing our model once it's chosen.]

---

## 3. Pre-processing

### Exploratory data analysis

Before trying any models, we looked at what the features actually look like.
Since every feature is a word proportion, most values are very small, and a
lot of them are exactly zero because most emails don't contain most of the
words. Depending on the feature, between 28% and 99% of the observed values
are zero, and the nonzero values have a long right tail. [Figure: histogram
of one feature before and after the log transform.]

This shape affects which models make sense. Tree-based models only care
about the order of the values, so they don't need any changes. Linear models
and anything based on distances get dominated by the few large values in the
tail, so for those models we applied the transform log(1 + 10,000x). The
constant 10,000 is there because the values are so small. Without it, the
log would be almost linear over the range of the data and wouldn't do much.
With it, a word appearing even once in a long email gives a clear jump away
from zero. [Effect of this choice on AUC/TPR goes here once rerun on all
3,000 emails.]

### Missing values

We expected the missing values might mean something, for example that
certain words are hidden more often in spam. That doesn't seem to be the
case. In both training sets almost exactly 20% of values are missing, and the
rate is the same for spam and non-spam (20.0% vs 20.0% in spamTrain1, 20.5%
vs 20.1% in spamTrain2). Missingness in one feature is basically unrelated to
missingness in any other (the largest correlation between any two features'
missing indicators is 0.09). The number of missing values per email averages
6 with a standard deviation of about 2.2, which is what you would get if each
of the 30 values were hidden independently with probability 0.2. It is also
uncorrelated with the label. Our conclusion is that the values were removed
at random, so the fact that a value is missing doesn't tell us anything about
whether the email is spam.

Because of this we used simple imputation instead of anything more complicated.
For the linear models, each missing value is replaced with the mean of that
feature (after the log transform), computed only on the training data. The
random forest can handle missing values directly, so we left them as missing
there. [Result: adding missing-value indicator features made things worse,
number to be rerun.]

### Comparing the two training sets

When we received spamTrain2, we checked whether it looked like spamTrain1
before combining them. The spam rate is a little lower (38.2% vs 41.4%), but
that difference is not statistically significant (chi-squared test, p = 0.08).
For every feature, a Kolmogorov-Smirnov test found no significant difference
between the two sets, both overall (all p > 0.24) and within spam and within
non-spam separately (all p > 0.1). The correlations between features are also
very similar. The correlation matrices of the two sets have a correlation of
0.93 with each other, which is actually higher than what we got between two
random halves of spamTrain1 (0.85). There are no duplicate emails within or
between the sets, and there is no pattern in the labels based on row order.

From this we concluded that the two sets are most likely random samples of
the same group of emails. That told us two things. It was reasonable to
combine them into one training set of 3,000 emails, and cross-validation on
the combined set should give a fair estimate of how we will do on the test
set, assuming it comes from the same source. [Feature selection: we didn't
drop any features. Add a sentence if we test this.]

---

## 4. Testing

### How we evaluated models

Since we don't have the test set, all of our testing used the labeled data we
had. Our main method was repeated stratified 10-fold cross-validation: we
split the data into 10 folds, trained on 9 and scored the 10th, and repeated
this 10 times with different random splits. Each training fold has 2,700
emails, which is close to the 3,000 the final model is trained on. For the
TPR at 1% FPR we used the exact formula from the evaluation script so our
numbers match how we will actually be graded. Everything that is computed
from data, such as imputation means, scaling, and the statistics used to
combine models, is computed inside the training folds only, so no
information from the test fold leaks into training.

We also used the two training sets as a second check. We trained on
spamTrain1 and tested on spamTrain2, then the other way around. This is the
closest thing we have to the real grading setup, where the model is trained
on one sample and tested on a completely separate one. We did not use these
two numbers to choose between models, only to make sure a model that looked
good in cross-validation didn't fall apart on a new set.

### Our pre-submission and what we learned from it

For the pre-submission we used an equal-weight ensemble of logistic
regression, an RBF support vector machine and a random forest, trained on
spamTrain1. It placed 3rd out of about 23 groups, with an AUC of 0.889 and a
TPR at 1% FPR of 0.400 on spamTrain2. [Check these match the leaderboard.]

Once spamTrain2 was released, we noticed that this same model does much
better in the other direction. Trained on spamTrain2 and tested on
spamTrain1, it gets an AUC of 0.925 and a TPR of 0.512. Since the two sets
look the same statistically, this tells us spamTrain2 is just a harder set to
predict, and that a single test set of 1,500 emails gives a fairly noisy
score. A difference of a few places on the leaderboard could easily come
from which emails happened to be in the test set.

This changed how we approached the final submission. With that much noise,
it would be easy to keep adjusting the model until it looked better on our
data and end up worse on the real test set. To avoid that, we wrote down the
models we wanted to try and the rule for accepting a change before running
anything. A new model only replaces the current one if it does at least as
well on both metrics, wins in most of the repeated cross-validation runs, and
doesn't get noticeably worse on either of the cross-set checks. If two models
are basically tied, we keep the simpler one. [Add the bootstrap noise check
if we adopt it.]

### Choosing which algorithms to try

Rather than testing every classifier we could find, we tried to reason from
the data about what should work. A few things stood out from the
exploratory analysis. There are only 30 features and 3,000 emails, so a
linear model has plenty of data to estimate its coefficients. Each feature is
the frequency of one word, and it seemed likely that each word adds its own
amount of evidence for or against spam without depending much on the other
words. That is exactly the assumption logistic regression makes. Our earlier
experiments backed this up. On spamTrain1, plain logistic regression on the
log-transformed features reached an AUC of about 0.922, and gradient boosting
did best with very shallow trees (4 leaves), which suggests there aren't many
important interactions between words. [These are spamTrain1-only numbers,
replace with the 3,000-email results.]

Some models seemed like a bad fit from the start, and the results agreed:

- Gaussian naive Bayes assumes each feature is roughly normally distributed
  within each class. Our features are mostly zeros with a long tail, so this
  assumption is badly wrong. It is also the non-competitive baseline.
- A single decision tree was too unstable, with an AUC of only about 0.86.
- k-nearest neighbors reached about 0.90. Distances between emails aren't
  very meaningful when most of the values are zero or filled in with a mean.
- Gradient boosting with deeper trees did worse than with shallow trees,
  which again points to the signal being mostly additive.

We also tested whether searching over many combinations of models helps. On
spamTrain1, we picked the best of 385 ensembles using half the data and then
scored that choice on the other half. The searched ensemble scored an AUC of
0.921 and a TPR of 0.53. Simply averaging all the models without any
selection did slightly better (0.922 and 0.54), and plain logistic regression
alone was about the same. Searching mostly found combinations that got lucky
on that particular half, so for the final model we decided to only combine a
small number of models that we had a specific reason to include.

Looking at our pre-submission model with this in mind, we expected the SVM
to be nearly redundant. With gamma = 0.002 and 30 standardized features, the
typical squared distance between two emails is around 60, so the kernel
behaves almost like a linear model, and its scores had a correlation of 0.98
with the logistic regression's. When we tested it, though, removing the SVM
lowered the AUC in all 10 cross-validation repeats (by about 0.001), and it
did worse on both cross-set checks, so we kept it. [Rewrite once the results
table is in.]

[Final results table and model choice go here.]

---

## 5. Recommendations

### Choosing a metric

If this filter were actually deployed for one person, the two kinds of
mistakes would not cost the same. If a spam email ends up in the inbox, the
user deletes it and moves on. If a real email ends up in the spam folder, the
user might never see it, and it could be something important like a job
offer or a bill. Because of this, we don't think overall accuracy is a good
metric. A filter could have high accuracy while still hiding a lot of real
email, especially if spam is a large part of the user's mail.

We think the best metric is the one used for grading: the true positive rate
at a fixed, low false positive rate. The false positive rate limit should
come from what the user is willing to accept, and 1% might even be too high
for some people. Another useful number is the fraction of emails in the spam
folder that are actually spam (precision), since that is closer to what the
user experiences when they check their spam folder.

### What this means for the classifier

Our classifier outputs a score, not a yes or no, so to deploy it we would
need to pick a threshold. Instead of using a default like 0.5, the threshold
should be set so that the false positive rate on recent labeled email stays
below the target. This means the part of the model that matters most is how
well it ranks the emails that look most like spam, since that is where the
threshold ends up.

There are a few more things we would watch out for. About 40% of our
training emails are spam, but a real user's mail could be very different,
which changes how the threshold behaves. Spam also changes over time as
spammers change their wording, so a model trained once will slowly get
worse. Since the filter is personalized, it would need to be retrained
periodically on that user's own recent email.

### Getting feedback from users

The easiest source of feedback is the "report spam" and "not spam" buttons
most email clients already have. Every time the user moves an email out of
the spam folder, that is a confirmed false positive, so the rate of these
rescues gives a live estimate of the false positive rate. Every time the user
reports a spam email from their inbox, that is a confirmed false negative.
Both can be added to the training data the next time the model is retrained.

There are also signals the user doesn't have to think about. If they
regularly open and reply to emails from a sender, those emails are very
likely not spam. If they delete emails without opening them, they are more
likely to be spam, though this is weaker evidence. We would also suggest
occasionally asking the user to label a few emails the model was unsure
about, meaning the ones with scores close to the threshold. Those are the
emails where a correct label helps the model the most, and it only takes the
user a few seconds.
