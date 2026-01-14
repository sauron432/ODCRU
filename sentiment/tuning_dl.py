from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV,StratifiedKFold, train_test_split
import keras_tuner as kt
import tensorflow as tf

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

X_train_dl = X_train_tfidf.toarray()
X_test_dl = X_test_tfidf.toarray()

def tune_dl_model(hp):
    model = tf.keras.Sequential([
    tf.keras.layers.Dense(units=hp.Int('units', min_value=32, max_value=512, step=32), activation='relu'),
    tf.keras.layers.Dropout(rate=hp.Float('dropout', min_value=0.1, max_value=0.5, step=0.1)),
    tf.keras.layers.Dense(units=hp.Int('units', min_value=32, max_value=512, step=32), activation='relu'),
    tf.keras.layers.Dropout(rate=hp.Float('dropout', min_value=0.1, max_value=0.5, step=0.1)),
    tf.keras.layers.Dense(units=hp.Int('units', min_value=32, max_value=512, step=32), activation='relu'),
    tf.keras.layers.Dropout(rate=hp.Float('dropout', min_value=0.1, max_value=0.5, step=0.1)),
    tf.keras.layers.Dense(3, activation='softmax')
    ])
    lr = hp.Float("lr", min_value=1e-4, max_value=1e-2, sampling="log")
    optimizer = tf.keras.optimizers.Adam(learning_rate = lr)
    model.compile(
    optimizer=optimizer,
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
    )
    return model

tuner = kt.RandomSearch(tune_dl_model, objective='val_accuracy', max_trials=3)
tuner.search(X_train_dl, y_train, epochs=10, validation_split=0.2)
models = tuner.get_best_models(num_models=2)
best_model = models[0]
best_hps = tuner.get_best_hyperparameters(num_trials=3)[0]
print(best_model)
print(f"Optimal Units: {best_hps.get('units')}")
print(f"Optimal Learning Rate: {best_hps.get('lr')}")