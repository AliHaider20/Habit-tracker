import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm

BEHAVIOR_COLORS = {
    "Nose": "#0284c7",
    "Nail": "#d97706",
    "Eye":  "#7c3aed",
}

def behavior_color(name, fallback_index):
    for key, color in BEHAVIOR_COLORS.items():
        if key in name:
            return color
    # fall back to tab10 for unknown behavior types
    return cm.tab10(fallback_index % 10)

def analyze_habit_log(csv_file="habit_log.csv"):
    if not os.path.exists(csv_file):
        print(f"Error: '{csv_file}' not found. Run the habit tracker first.")
        return

    df = pd.read_csv(csv_file)
    if df.empty:
        print(f"'{csv_file}' is empty. No data to plot.")
        return

    df['Timestamp'] = pd.to_datetime(df['Timestamp'])
    df['Hour'] = df['Timestamp'].dt.hour
    df['Date'] = df['Timestamp'].dt.date

    print("=" * 50)
    print("       HABIT TRACKING SUMMARY REPORT")
    print("=" * 50)
    print(f"Total Logged Episodes : {len(df)}")
    print(f"Date Range            : {df['Date'].min()} to {df['Date'].max()}")
    print("\nBreakdown by Behavior:")
    print(df['Behavior_Detected'].value_counts().to_string())
    print("=" * 50)

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # --- Chart 1: Total Occurrences by Behavior ---
    behavior_counts = df['Behavior_Detected'].value_counts()
    colors = [behavior_color(b, i) for i, b in enumerate(behavior_counts.index)]

    bars = axes[0].bar(behavior_counts.index, behavior_counts.values, color=colors, width=0.4)
    axes[0].set_title('Total Logged Occurrences', fontsize=12, fontweight='bold', pad=12)
    axes[0].set_ylabel('Number of Incidents', fontsize=10)
    axes[0].set_xticklabels(behavior_counts.index, rotation=15, ha='right', fontsize=9)
    axes[0].grid(axis='y', linestyle='--', alpha=0.7)

    for bar in bars:
        yval = bar.get_height()
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            yval + 0.1,
            int(yval),
            ha='center', va='bottom', fontweight='bold'
        )

    # --- Chart 2: Hourly Frequency Distribution ---
    hourly_df = df.groupby(['Hour', 'Behavior_Detected']).size().unstack(fill_value=0)
    hourly_df = hourly_df.reindex(range(24), fill_value=0)

    bar_colors = [behavior_color(b, i) for i, b in enumerate(hourly_df.columns)]

    hourly_df.plot(kind='bar', stacked=True, ax=axes[1], color=bar_colors, width=0.75)
    axes[1].set_title('Habit Frequency by Hour of Day', fontsize=12, fontweight='bold', pad=12)
    axes[1].set_xlabel('Hour (24-Hour Clock)', fontsize=10)
    axes[1].set_ylabel('Logged Events', fontsize=10)
    axes[1].set_xticklabels(range(24), rotation=0, fontsize=8)
    axes[1].legend(title='Behavior', frameon=True)
    axes[1].grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()

    output_image = "habit_summary.png"
    plt.savefig(output_image, dpi=300)
    print(f"\n[SUCCESS] Summary chart saved to '{output_image}'.")
    plt.show()

if __name__ == "__main__":
    analyze_habit_log()
