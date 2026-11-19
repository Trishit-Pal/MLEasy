from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ---- 1. Eight short messages, and what each one is ----
messages = [
    "win a free prize now",
    "free money win now",
    "claim your free prize",
    "win money now",
    "are we meeting for lunch",
    "see you at the meeting",
    "lunch at noon",
    "your prize essay was good",
]
kind = ["spam", "spam", "spam", "spam", "normal", "normal", "normal", "normal"]

# ---- 2. Turn each message into word counts: one column for each different word ----
counter = CountVectorizer()
counts = counter.fit_transform(messages)
print("number of different words:", len(counter.get_feature_names_out()))

# ---- 3. Naive Bayes for counts. alpha=1 adds 1 to every count, so that no word has a chance of 0. ----
model = MultinomialNB(alpha=1.0)
model.fit(counts, kind)

# ---- 4. Try new messages ----
new_messages = ["free prize", "lunch meeting now", "win a free lunch", "hello"]
chances = model.predict_proba(counter.transform(new_messages))      # columns in the order of model.classes_
print("order of the groups:", list(model.classes_))
for message, row, answer in zip(new_messages, chances, model.predict(counter.transform(new_messages))):
    print(f"{message!r:22s} chance of spam = {row[1]:.3f}  ->  {answer}")
