from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV,StratifiedKFold, train_test_split

from src.config import *
from src.data_loader import load_data
from src.preprocessing import clean_text
from src.feature_engineering import tfidf_features

df = load_data("data/sentiment_analysis.csv")
df["clean_text"] = df["text"].apply(clean_text)
df["sentiment_encoded"] = df["sentiment"].map({
    "negative": 0,
    "neutral": 1,
    "positive": 2
})

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["sentiment_encoded"],
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df["sentiment_encoded"]
)

X_train_tfidf, X_test_tfidf, vectorizer = tfidf_features(
    X_train, X_test, MAX_FEATURES
)


model = MultinomialNB()
param_grid = {
    'alpha': [0.01, 0.1, 1.0],
    'fit_prior': [True, False]
}

cv = StratifiedKFold(
    n_splits=4,
    shuffle=True,
    random_state=RANDOM_STATE
)

grid = GridSearchCV(
    model,
    param_grid,
    scoring='f1',
    cv=cv,
    n_jobs=-1,
    verbose=2,
    return_train_score=True,
    refit=True
)

grid.fit(X_train_tfidf,y_train)

print("Best Parameters:",grid.best_params_)