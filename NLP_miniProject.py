#Task1: import the required python libraries and load the csv files
import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("spam.csv")
# --Display first 5 rows
print(df.head())
# --Number of rows & columns
print(df.shape)
# --Number of spams and hams
counts = df["Category"].value_counts()
# print(counts)
print(counts)
# Task2: Visualize the Dataset
# --Creating a bar chart
counts.plot(kind="bar")
plt.title("spam v/s ham")
plt.xlabel("Message Type")
plt.ylabel("Number of messages")
plt.show()

# Task3: Convert target labels into numerical values
df["Category"] = df["Category"].map({"ham":0,"spam":1})

# --Separating input and output
x = df["Message"]
y = df["Category"]

# Task4: Splitting the dataset into train and test
from sklearn.model_selection import train_test_split
# --initializing the variables
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=42)

# Task5: Converting text into numbers
from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer(stop_words="english")
x_train_vector = vectorizer.fit_transform(x_train)
x_test_vector = vectorizer.transform(x_test)

# Task6: Train machine Learning model (LogisticRegression)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(x_train_vector, y_train)

# Task7: Make Predictions
predictions = model.predict(x_test_vector)

# Task8: Evaluate The model (test accuracy)
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)
percentage_accuracy = accuracy * 100
print("Percentage: ", round(percentage_accuracy, 2), "%")


# Task9: Take input from the user
message = input("Enter Message: ")
message_vector = vectorizer.transform([message])
predictMessage = model.predict(message_vector)

# # --condition for the prediction
if predictMessage[0] == 1:
    print("This Message is Spam")
else:
    print("This message is Ham")

# Task10: Confusion Matrix (Show's how many spam messages were predicted as ham, ham as ham and vice versa)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
confusion = confusion_matrix(y_test, predictions)
display = ConfusionMatrixDisplay(confusion_matrix=confusion, display_labels=["ham","spam"])
display.plot()
plt.show()
