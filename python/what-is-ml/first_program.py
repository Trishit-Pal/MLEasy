import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestCentroid

# ================= 1. Predict a number =================
hours = np.array([[1], [2], [3], [4], [5]])        # the input: hours studied (one row for each student)
score = np.array([35, 45, 50, 62, 68])             # the answer: the exam score of each student

model = LinearRegression()                         # choose a kind of model
model.fit(hours, score)                            # training: the model learns from the examples
predicted_score = model.predict([[6]])[0]          # ask about a new student who studied 6 hours
print(f"Predicted score for 6 hours of study: {predicted_score:.1f}")

# ================= 2. Choose a group =================
# two inputs for each email: the number of links, and the number of exclamation marks
emails = np.array([[0, 1], [1, 0], [0, 0], [8, 6], [7, 9], [9, 7]])
kind = np.array(["normal", "normal", "normal", "spam", "spam", "spam"])    # the answer for each email

sorter = NearestCentroid()                         # a model that remembers the centre of each group
sorter.fit(emails, kind)
new_emails = [[6, 5], [1, 1]]
guesses = sorter.predict(new_emails)
print(f"An email with 6 links and 5 exclamation marks is: {guesses[0]}")
print(f"An email with 1 link and 1 exclamation mark is:   {guesses[1]}")

# ================= 3. Find groups =================
# two inputs for each customer: visits in a month, and money spent. There are NO answers this time.
customers = np.array([[2, 10], [3, 15], [2, 12], [20, 90], [22, 110], [19, 95]])

finder = KMeans(n_clusters=2, n_init=10, random_state=0)   # look for 2 groups
finder.fit(customers)                                      # note: fit gets only the inputs
groups = finder.labels_
print(f"Group found for each customer: {groups}")
