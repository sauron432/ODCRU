from sklearn.naive_bayes import MultinomialNB
from src.config import *

def train_naive_bayes(X_train, y_train):
    model = MultinomialNB(alpha=ALPHA , fit_prior=FIT_PRIOR)
    model.fit(X_train, y_train)
    return model