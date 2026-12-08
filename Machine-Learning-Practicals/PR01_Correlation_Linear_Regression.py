# PR1: Correlation and Linear Regression
# Dataset: Student Performance Dataset
# Expected columns in the manual's displayed dataset:
# weekly_self_study_hours, total_score
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv("student_performance.csv")
print(data.head())
print("\\nCorrelation Matrix:")
print(data.corr(numeric_only=True))

# The PDF's sample output uses these actual column names.
X = data[["weekly_self_study_hours"]]
y = data["total_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Sort the x-values so the regression line is drawn in order.
plot_data = X_test.copy()
plot_data["actual"] = y_test
plot_data = plot_data.sort_values("weekly_self_study_hours")
plt.scatter(plot_data["weekly_self_study_hours"], plot_data["actual"],
            color="blue", label="Actual")
plt.plot(plot_data["weekly_self_study_hours"],
         model.predict(plot_data[["weekly_self_study_hours"]]),
         color="red", linewidth=2, label="Regression Line")
plt.xlabel("Weekly Self Study Hours")
plt.ylabel("Total Score")
plt.title("Study Hours vs Exam Score")
plt.legend()
plt.show()
