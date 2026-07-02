"""
Train Route Analysis and Journey Time Prediction
Complete Data Science Solution
================================================================
Levels 1-6: Data Overview, Cleaning, EDA, Visualization, ML Model, Prediction System
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# ============================================================
# LEVEL 1: DATA OVERVIEW
# ============================================================
print("=" * 70)
print("LEVEL 1: DATA OVERVIEW")
print("=" * 70)

# Task 1.1: Load dataset and examine structure
df = pd.read_csv('Dataset1.csv')

print("\n--- Task 1.1: Dataset Summary ---")
print(f"Total Records (Rows): {df.shape[0]}")
print(f"Total Columns: {df.shape[1]}")
print(f"\nColumn Names:\n{list(df.columns)}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nDataset Info:")
df.info()

# Task 1.2: Create train-wise route table
print("\n--- Task 1.2: Train-wise Route Table ---")
train_routes = df.groupby('Train_No').agg(
    Start_Station=('Station_Name', 'first'),
    End_Station=('Station_Name', 'last')
).reset_index()
print(f"\nTrain-wise Route Summary:")
print(train_routes.head(10))
print(f"\nTotal Unique Trains: {train_routes.shape[0]}")

# Task 1.3: Descriptive statistics
print("\n--- Task 1.3: Descriptive Statistics ---")
stats_distance = df['Distance'].describe()
stats_stops = df.groupby('Train_No')['Station_Code'].nunique().describe()

print(f"\nDistance Statistics:\n{stats_distance}")
print(f"\nNumber of Stops per Train Statistics:\n{stats_stops}")

# Task 1.4: Data quality inspection
print("\n--- Task 1.4: Data Quality Report ---")
print(f"Missing Values:\n{df.isnull().sum()}")
print(f"\nNull Values (%):\n{(df.isnull().sum() / len(df)) * 100}")
print(f"\nDuplicate Records: {df.duplicated().sum()}")
print(f"\nInconsistent Values Check:")
print(f"  Distance < 0: {(df['Distance'] < 0).sum()}")
print(f"  Missing Station Names: {df['Station_Name'].isnull().sum()}")
print(f"  Empty Station Codes: {(df['Station_Code'] == '').sum()}")
print(f"  Invalid Time Formats: {(df['Arrival_time'].isnull().sum() + df['Departure_Time'].isnull().sum())}")


# ============================================================
# LEVEL 2: DATA CLEANING & FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 70)
print("LEVEL 2: DATA CLEANING & FEATURE ENGINEERING")
print("=" * 70)

# Task 2.1: Data Cleaning
print("\n--- Task 2.1: Data Cleaning ---")
# Check for duplicates and missing values
print(f"Duplicates before removal: {df.duplicated().sum()}")
df_clean = df.drop_duplicates()
print(f"Duplicates after removal: {df_clean.duplicated().sum()}")

# Handle missing values - forward fill for station names within same train
df_clean['Station_Name'] = df_clean.groupby('Train_No')['Station_Name'].transform(
    lambda x: x.ffill().bfill()
)
df_clean['Station_Code'] = df_clean.groupby('Train_No')['Station_Code'].transform(
    lambda x: x.ffill().bfill()
)

# Ensure Distance is numeric and non-negative
df_clean['Distance'] = pd.to_numeric(df_clean['Distance'], errors='coerce').fillna(0)
df_clean['Distance'] = df_clean['Distance'].abs()

print(f"Cleaning completed. Final shape: {df_clean.shape}")

# Task 2.2: Time Formatting
print("\n--- Task 2.2: Time Formatting ---")
# Convert time columns to string and pad
df_clean['Arrival_time'] = df_clean['Arrival_time'].astype(str).str.strip()
df_clean['Departure_Time'] = df_clean['Departure_Time'].astype(str).str.strip()

# Add reference date for datetime conversion
df_clean['Arrival_dt'] = pd.to_datetime('2026-06-27 ' + df_clean['Arrival_time'], errors='coerce')
df_clean['Departure_dt'] = pd.to_datetime('2026-06-27 ' + df_clean['Departure_Time'], errors='coerce')

# Handle overnight journeys: if departure < arrival, add 1 day
mask_overnight = df_clean['Departure_dt'] < df_clean['Arrival_dt']
df_clean.loc[mask_overnight, 'Departure_dt'] += pd.Timedelta(days=1)

print("Time columns converted to datetime format")

# Task 2.3: Calculate Journey Duration
print("\n--- Task 2.3: Journey Duration ---")
# For each station stop, calculate waiting time
df_clean['Stop_Duration'] = (df_clean['Departure_dt'] - df_clean['Arrival_dt']).dt.total_seconds() / 60
df_clean['Stop_Duration'] = df_clean['Stop_Duration'].clip(lower=0)

# Calculate journey duration per train (from first departure to last arrival)
train_journey = df_clean.groupby('Train_No').agg(
    First_Station=('Station_Name', 'first'),
    Last_Station=('Station_Name', 'last'),
    Start_Time=('Departure_dt', 'first'),
    End_Time=('Arrival_dt', 'last'),
    Total_Distance=('Distance', 'max'),
    Num_Stops=('Station_Code', 'nunique')
).reset_index()

# Handle overnight for journey duration
mask_journey_overnight = train_journey['End_Time'] < train_journey['Start_Time']
train_journey.loc[mask_journey_overnight, 'End_Time'] += pd.Timedelta(days=1)

train_journey['Journey_Duration_Min'] = (
    (train_journey['End_Time'] - train_journey['Start_Time']).dt.total_seconds() / 60
)
train_journey['Journey_Duration_Hours'] = train_journey['Journey_Duration_Min'] / 60

print(f"Journey Duration calculated for {len(train_journey)} trains")
print(train_journey[['Train_No', 'First_Station', 'Last_Station',
                     'Total_Distance', 'Num_Stops',
                     'Journey_Duration_Hours']].head())

# Task 2.4: Feature Engineering
print("\n--- Task 2.4: Feature Engineering ---")
# Merge features back to main dataframe
df_clean = df_clean.merge(
    train_journey[['Train_No', 'Total_Distance', 'Num_Stops',
                   'Journey_Duration_Min', 'Journey_Duration_Hours']],
    on='Train_No',
    how='left'
)

# Route Length feature (distance between consecutive stations)
df_clean['Route_Length'] = df_clean.groupby('Train_No')['Distance'].diff().fillna(0)
df_clean['Route_Length'] = df_clean['Route_Length'].abs()

print(f"Feature Engineered Dataset Columns:\n{list(df_clean.columns)}")
print(f"\nFeature Engineered Dataset Shape: {df_clean.shape}")

# Save cleaned dataset
df_clean.to_csv('Clean_Dataset.csv', index=False)
train_journey.to_csv('Feature_Engineered_Dataset.csv', index=False)
print("\nClean and Feature Engineered datasets saved!")


# ============================================================
# LEVEL 3: DATA EXPLORATION (EDA)
# ============================================================
print("\n" + "=" * 70)
print("LEVEL 3: DATA EXPLORATION (EDA)")
print("=" * 70)

# Task 3.1: Compare journey duration across different routes
print("\n--- Task 3.1: Journey Duration by Route ---")
route_analysis = train_journey.groupby('First_Station').agg(
    Avg_Duration_Hours=('Journey_Duration_Hours', 'mean'),
    Max_Duration_Hours=('Journey_Duration_Hours', 'max'),
    Min_Duration_Hours=('Journey_Duration_Hours', 'min'),
    Avg_Distance=('Total_Distance', 'mean'),
    Num_Trains=('Train_No', 'count')
).sort_values('Avg_Duration_Hours', ascending=False)

print("Top 10 Routes by Average Journey Duration:")
print(route_analysis.head(10))

# Task 3.2: Find highest and lowest traffic stations
print("\n--- Task 3.2: Station Traffic Analysis ---")
station_traffic = df_clean['Station_Name'].value_counts().reset_index()
station_traffic.columns = ['Station_Name', 'Train_Count']

print("Top 10 Highest Traffic Stations:")
print(station_traffic.head(10))

print("\nBottom 10 Lowest Traffic Stations:")
print(station_traffic.tail(10))

# Task 3.3: Distance vs Journey Duration analysis
print("\n--- Task 3.3: Distance vs Journey Duration ---")
correlation = train_journey['Total_Distance'].corr(train_journey['Journey_Duration_Min'])
print(f"Correlation between Distance and Journey Duration: {correlation:.4f}")

# Speed analysis
train_journey['Avg_Speed_kmh'] = train_journey['Total_Distance'] / (train_journey['Journey_Duration_Hours'] + 0.001)
print(f"\nSpeed Statistics (km/h):")
print(train_journey['Avg_Speed_kmh'].describe())


# ============================================================
# LEVEL 4: DATA VISUALIZATION
# ============================================================
print("\n" + "=" * 70)
print("LEVEL 4: DATA VISUALIZATION")
print("=" * 70)

os.makedirs('charts', exist_ok=True)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Task 4.1: Journey Duration by Route (Bar Chart)
print("\n--- Task 4.1: Journey Duration by Route ---")
top_routes = train_journey.groupby('First_Station')['Journey_Duration_Hours'].mean().sort_values(ascending=False).head(15)

plt.figure(figsize=(14, 7))
top_routes.plot(kind='bar', color='steelblue', edgecolor='black')
plt.title('Top 15 Routes by Average Journey Duration', fontsize=16, fontweight='bold')
plt.xlabel('Starting Station', fontsize=12)
plt.ylabel('Average Journey Duration (Hours)', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('charts/bar_journey_duration_by_route.png', dpi=150)
plt.close()
print("Saved: charts/bar_journey_duration_by_route.png")

# Task 4.2: Station-wise Train Traffic (Bar Chart)
print("\n--- Task 4.2: Station Traffic Chart ---")
top_stations = station_traffic.head(15)

plt.figure(figsize=(14, 7))
bars = plt.bar(range(len(top_stations)), top_stations['Train_Count'].values,
               color='coral', edgecolor='black')
plt.title('Top 15 Stations by Train Traffic', fontsize=16, fontweight='bold')
plt.xlabel('Station Name', fontsize=12)
plt.ylabel('Number of Trains', fontsize=12)
plt.xticks(range(len(top_stations)), top_stations['Station_Name'].values, rotation=45, ha='right')
plt.tight_layout()
plt.savefig('charts/bar_station_traffic.png', dpi=150)
plt.close()
print("Saved: charts/bar_station_traffic.png")

# Task 4.3: Distance vs Journey Duration Scatter Plot
print("\n--- Task 4.3: Distance vs Journey Duration Scatter Plot ---")
plt.figure(figsize=(12, 8))
scatter = plt.scatter(train_journey['Total_Distance'],
                      train_journey['Journey_Duration_Hours'],
                      c=train_journey['Num_Stops'], cmap='viridis',
                      alpha=0.6, edgecolors='black', linewidth=0.5, s=50)

# Add regression line
z = np.polyfit(train_journey['Total_Distance'], train_journey['Journey_Duration_Hours'], 1)
p = np.poly1d(z)
plt.plot(train_journey['Total_Distance'].sort_values(),
         p(train_journey['Total_Distance'].sort_values()),
         "r--", linewidth=2, label=f'Trend Line (y={z[0]:.4f}x+{z[1]:.2f})')

plt.colorbar(scatter, label='Number of Stops')
plt.title('Distance vs Journey Duration', fontsize=16, fontweight='bold')
plt.xlabel('Total Distance (km)', fontsize=12)
plt.ylabel('Journey Duration (Hours)', fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig('charts/scatter_distance_vs_duration.png', dpi=150)
plt.close()
print("Saved: charts/scatter_distance_vs_duration.png")

# Line Chart: Distance vs Duration relationship
print("\n--- Line Chart: Distance Trend ---")
distance_bins = pd.cut(train_journey['Total_Distance'],
                       bins=[0, 100, 300, 500, 1000, 2000, 5000],
                       labels=['0-100', '100-300', '300-500', '500-1000', '1000-2000', '2000+'])
distance_trend = train_journey.groupby(distance_bins)['Journey_Duration_Hours'].mean()

plt.figure(figsize=(10, 6))
plt.plot(range(len(distance_trend)), distance_trend.values,
         marker='o', linewidth=2, markersize=8, color='darkgreen')
plt.title('Average Journey Duration by Distance Range', fontsize=16, fontweight='bold')
plt.xlabel('Distance Range (km)', fontsize=12)
plt.ylabel('Average Journey Duration (Hours)', fontsize=12)
plt.xticks(range(len(distance_trend)), distance_trend.index.tolist(), rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('charts/line_distance_trend.png', dpi=150)
plt.close()
print("Saved: charts/line_distance_trend.png")

# Histogram: Journey Duration Distribution
print("\n--- Histogram: Journey Duration Distribution ---")
plt.figure(figsize=(12, 6))
plt.hist(train_journey['Journey_Duration_Hours'], bins=50,
         color='skyblue', edgecolor='black', alpha=0.7)
plt.axvline(train_journey['Journey_Duration_Hours'].mean(),
            color='red', linestyle='--', linewidth=2,
            label=f"Mean: {train_journey['Journey_Duration_Hours'].mean():.2f}h")
plt.axvline(train_journey['Journey_Duration_Hours'].median(),
            color='green', linestyle='--', linewidth=2,
            label=f"Median: {train_journey['Journey_Duration_Hours'].median():.2f}h")
plt.title('Distribution of Journey Duration', fontsize=16, fontweight='bold')
plt.xlabel('Journey Duration (Hours)', fontsize=12)
plt.ylabel('Number of Trains', fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig('charts/histogram_journey_duration.png', dpi=150)
plt.close()
print("Saved: charts/histogram_journey_duration.png")

# Box Plot: Duration by Distance Category
print("\n--- Box Plot: Duration by Distance Category ---")
train_journey['Distance_Category'] = pd.cut(
    train_journey['Total_Distance'],
    bins=[0, 100, 500, 1000, 2000, 5000],
    labels=['Short (0-100)', 'Medium (100-500)',
            'Long (500-1000)', 'Very Long (1000-2000)', 'Extreme (2000+)']
)

plt.figure(figsize=(14, 7))
sns.boxplot(data=train_journey.dropna(subset=['Distance_Category']),
            x='Distance_Category', y='Journey_Duration_Hours',
            palette='Set2')
plt.title('Journey Duration Distribution by Distance Category', fontsize=16, fontweight='bold')
plt.xlabel('Distance Category', fontsize=12)
plt.ylabel('Journey Duration (Hours)', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('charts/boxplot_duration_by_distance.png', dpi=150)
plt.close()
print("Saved: charts/boxplot_duration_by_distance.png")

# Heatmap: Correlation between numerical features
print("\n--- Heatmap: Feature Correlation ---")
corr_features = train_journey[['Total_Distance', 'Num_Stops',
                                'Journey_Duration_Min', 'Journey_Duration_Hours',
                                'Avg_Speed_kmh']].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr_features, annot=True, cmap='RdBu_r', center=0,
            square=True, linewidths=1, fmt='.3f',
            cbar_kws={"shrink": 0.8})
plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('charts/heatmap_correlation.png', dpi=150)
plt.close()
print("Saved: charts/heatmap_correlation.png")

print("\nAll charts saved in 'charts/' directory!")


# ============================================================
# LEVEL 5: MACHINE LEARNING MODEL
# ============================================================
print("\n" + "=" * 70)
print("LEVEL 5: MACHINE LEARNING MODEL - LINEAR REGRESSION")
print("=" * 70)

# Task 5.1: Prepare dataset for ML
print("\n--- Task 5.1: Data Preparation ---")
features = ['Total_Distance', 'Num_Stops']
target = 'Journey_Duration_Min'

ml_data = train_journey.dropna(subset=features + [target])
X = ml_data[features]
y = ml_data[target]

print(f"Features: {features}")
print(f"Target: {target}")
print(f"Dataset size for ML: {len(ml_data)}")

# Task 5.2: Train-test split
print("\n--- Task 5.2: Train-Test Split ---")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training set size: {len(X_train)}")
print(f"Testing set size: {len(X_test)}")

# Task 5.3: Train Linear Regression
print("\n--- Task 5.3: Model Training ---")
model = LinearRegression()
model.fit(X_train, y_train)
print(f"Model trained successfully!")
print(f"Coefficients: Distance={model.coef_[0]:.4f}, Num_Stops={model.coef_[1]:.4f}")
print(f"Intercept: {model.intercept_:.4f}")

# Task 5.4: Model Evaluation
print("\n--- Task 5.4: Model Evaluation ---")
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f} minutes")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f} minutes")
print(f"R2 Score: {r2:.4f}")
print(f"RMSE in hours: {rmse/60:.2f} hours")
print(f"MAE in hours: {mae/60:.2f} hours")

# Predictions vs Actual analysis
comparison = pd.DataFrame({
    'Actual_Min': y_test.values,
    'Predicted_Min': y_pred,
    'Actual_Hours': y_test.values / 60,
    'Predicted_Hours': y_pred / 60,
    'Error_Min': y_test.values - y_pred,
    'Error_Hours': (y_test.values - y_pred) / 60
})
print(f"\nSample Predictions vs Actual:")
print(comparison.head(10))
print(f"\nMean Error: {comparison['Error_Hours'].mean():.2f} hours")
print(f"Std Dev of Error: {comparison['Error_Hours'].std():.2f} hours")


# ============================================================
# LEVEL 6: FINAL PREDICTION SYSTEM
# ============================================================
print("\n" + "=" * 70)
print("LEVEL 6: FINAL JOURNEY TIME PREDICTION SYSTEM")
print("=" * 70)

class JourneyTimePredictor:
    """Complete Journey Time Prediction System"""

    def __init__(self, model, train_data):
        self.model = model
        self.train_data = train_data

    def predict_by_train(self, train_no):
        """Predict journey duration for a given train number"""
        train_info = self.train_data[self.train_data['Train_No'] == train_no]
        if train_info.empty:
            return None, f"Train {train_no} not found in dataset"

        distance = train_info['Total_Distance'].values[0]
        stops = train_info['Num_Stops'].values[0]
        features = pd.DataFrame([[distance, stops]],
                                columns=['Total_Distance', 'Num_Stops'])

        predicted_min = self.model.predict(features)[0]
        predicted_hours = predicted_min / 60

        actual_min = train_info['Journey_Duration_Min'].values[0]
        actual_hours = train_info['Journey_Duration_Hours'].values[0]

        route = f"{train_info['First_Station'].values[0]} -> {train_info['Last_Station'].values[0]}"

        return {
            'train_no': train_no,
            'route': route,
            'distance_km': distance,
            'num_stops': stops,
            'predicted_min': predicted_min,
            'predicted_hours': predicted_hours,
            'actual_min': actual_min,
            'actual_hours': actual_hours,
            'error_min': abs(actual_min - predicted_min),
            'error_hours': abs(actual_hours - predicted_hours),
            'accuracy_pct': 100 - (abs(actual_min - predicted_min) / actual_min * 100)
        }, None

    def predict_by_params(self, distance, stops):
        """Predict journey duration given distance and stops"""
        features = pd.DataFrame([[distance, stops]],
                                columns=['Total_Distance', 'Num_Stops'])
        predicted_min = self.model.predict(features)[0]
        return {
            'distance_km': distance,
            'num_stops': stops,
            'predicted_min': predicted_min,
            'predicted_hours': predicted_min / 60
        }

    def visualize_prediction(self, predictions_list, title="Prediction Results"):
        """Visualize actual vs predicted journey duration"""
        if not predictions_list or 'actual_min' not in predictions_list[0]:
            print("No actual values available for comparison")
            return

        df_viz = pd.DataFrame(predictions_list)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # Scatter plot
        axes[0].scatter(range(len(df_viz)), df_viz['actual_hours'],
                       color='blue', s=100, label='Actual', alpha=0.7)
        axes[0].scatter(range(len(df_viz)), df_viz['predicted_hours'],
                       color='red', s=100, marker='x', label='Predicted', alpha=0.7)
        for i in range(len(df_viz)):
            axes[0].plot([i, i], [df_viz['actual_hours'].iloc[i],
                                  df_viz['predicted_hours'].iloc[i]],
                        color='gray', linestyle='--', alpha=0.5)
        axes[0].set_xticks(range(len(df_viz)))
        axes[0].set_xticklabels([f"Train {t}" for t in df_viz['train_no']],
                                rotation=45, ha='right')
        axes[0].set_ylabel('Journey Duration (Hours)', fontsize=11)
        axes[0].set_title('Actual vs Predicted Journey Duration', fontsize=13)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Bar chart of accuracy
        axes[1].bar(range(len(df_viz)), df_viz['accuracy_pct'],
                    color=['green' if a >= 80 else 'orange' if a >= 60 else 'red'
                          for a in df_viz['accuracy_pct']])
        axes[1].axhline(y=80, color='green', linestyle='--', alpha=0.5, label='80% Accuracy')
        axes[1].set_xticks(range(len(df_viz)))
        axes[1].set_xticklabels([f"Train {t}" for t in df_viz['train_no']],
                                rotation=45, ha='right')
        axes[1].set_ylabel('Accuracy (%)', fontsize=11)
        axes[1].set_title('Prediction Accuracy', fontsize=13)
        axes[1].set_ylim(0, 105)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('charts/prediction_comparison.png', dpi=150)
        plt.close()
        print("Saved: charts/prediction_comparison.png")

    def generate_report(self, predictions_list):
        """Generate a detailed evaluation report"""
        report_path = 'reports/prediction_report.txt'
        with open(report_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("JOURNEY TIME PREDICTION REPORT\n")
            f.write("=" * 60 + "\n\n")

            f.write("MODEL INFORMATION\n")
            f.write("-" * 40 + "\n")
            f.write(f"Algorithm: Linear Regression\n")
            f.write(f"Features: Distance (km), Number of Stops\n")
            f.write(f"Target: Journey Duration (minutes)\n\n")

            f.write("PERFORMANCE METRICS\n")
            f.write("-" * 40 + "\n")
            f.write(f"MAE: {mae:.2f} min ({mae/60:.2f} hrs)\n")
            f.write(f"RMSE: {rmse:.2f} min ({rmse/60:.2f} hrs)\n")
            f.write(f"R2 Score: {r2:.4f}\n\n")

            f.write("MODEL COEFFICIENTS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Distance Coefficient: {model.coef_[0]:.4f}\n")
            f.write(f"Stops Coefficient: {model.coef_[1]:.4f}\n")
            f.write(f"Intercept: {model.intercept_:.4f}\n")
            f.write(f"Formula: Duration = {model.coef_[0]:.4f} * Distance + {model.coef_[1]:.4f} * Stops + {model.intercept_:.4f}\n\n")

            if predictions_list and 'actual_min' in predictions_list[0]:
                f.write("SAMPLE PREDICTIONS\n")
                f.write("-" * 40 + "\n")
                for p in predictions_list[:10]:
                    f.write(f"Train {p['train_no']}: {p['route']}\n")
                    f.write(f"  Distance: {p['distance_km']} km, Stops: {p['num_stops']}\n")
                    f.write(f"  Actual: {p['actual_hours']:.2f}h, Predicted: {p['predicted_hours']:.2f}h\n")
                    f.write(f"  Error: {p['error_hours']:.2f}h, Accuracy: {p['accuracy_pct']:.1f}%\n\n")

            f.write("=" * 60 + "\n")
            f.write("END OF REPORT\n")
            f.write("=" * 60 + "\n")

        print(f"Report saved to: {report_path}")
        return report_path


# Initialize prediction system
predictor = JourneyTimePredictor(model, train_journey)

# Test predictions on sample trains
print("--- Testing Prediction System ---")
sample_trains = train_journey['Train_No'].sample(10, random_state=42).tolist()
predictions = []
for train_no in sample_trains:
    result, error = predictor.predict_by_train(train_no)
    if result:
        predictions.append(result)
        print(f"Train {result['train_no']:6d} | {result['route'][:40]:40s} | "
              f"Actual: {result['actual_hours']:6.2f}h | "
              f"Predicted: {result['predicted_hours']:6.2f}h | "
              f"Accuracy: {result['accuracy_pct']:5.1f}%")

# Visualize predictions
predictor.visualize_prediction(predictions)
predictor.generate_report(predictions)

# Interactive-like prediction for custom input
print("\n--- Custom Prediction Examples ---")
custom_inputs = [
    (500, 10, "Mumbai to Ahmedabad"),
    (1500, 25, "Delhi to Kolkata"),
    (200, 5, "Short Regional Route"),
]

for dist, stops, desc in custom_inputs:
    result = predictor.predict_by_params(dist, stops)
    print(f"{desc:30s} | Distance: {dist:4d}km | Stops: {stops:2d} | "
          f"Predicted: {result['predicted_hours']:.2f} hours")


# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("PROJECT SUMMARY")
print("=" * 70)
print(f"""
Dataset Shape: {df.shape}
Clean Dataset Shape: {df_clean.shape}
Unique Trains: {train_journey.shape[0]}
Unique Stations: {df_clean['Station_Name'].nunique()}

Model Performance:
  - MAE: {mae:.2f} min ({mae/60:.2f} hrs)
  - RMSE: {rmse:.2f} min ({rmse/60:.2f} hrs)
  - R2 Score: {r2:.4f}

Charts Generated: {len(os.listdir('charts'))} files in charts/
Reports Generated: {len(os.listdir('reports'))} files in reports/

All 6 Levels Completed Successfully!
""")
