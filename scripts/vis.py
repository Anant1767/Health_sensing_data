#Combined all four text files (flow, thorax, SPO2, and Flow Events)
# into a single DataFrame and directly visualize the signals using matplotlib.

import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse

def visualize_participant(participant_dir, downsample_factor=32):
    flow = pd.read_csv(
        os.path.join(participant_dir, "flow.txt"),
        sep=';', names=["time","flow"], engine="python",
        parse_dates=["time"], dayfirst=True
    )

    thorax = pd.read_csv(
        os.path.join(participant_dir, "Thorac - 30-05-2024.txt"),
        sep=';', names=["time","thorac"], engine="python",
        parse_dates=["time"], dayfirst=True
    )

    spo2 = pd.read_csv(
        os.path.join(participant_dir, "SPO2 - 30-05-2024.txt"),
        sep=';', names=["time","spo2"], engine="python",
        parse_dates=["time"], dayfirst=True
    )
    
    events = pd.read_csv(
        os.path.join(participant_dir, "Flow Events - 30-05-2024.txt"),
        sep=';', header=None,
        names=["time_range","value","event_type","sleep_stage"],
        engine="python"
    )

    events[['start_time','end_time']] = events['time_range'].str.split('-', expand=True)

    events['start_time'] = pd.to_datetime(events['start_time'], dayfirst=True, format="%d.%m.%Y %H:%M:%S,%f")

    start_dates = events['start_time'].dt.strftime("%d.%m.%Y")
    events['end_time'] = pd.to_datetime(
        start_dates + ' ' + events['end_time'],
        dayfirst=True,
        format="%d.%m.%Y %H:%M:%S,%f"
    )

    flow_ds = flow.iloc[::downsample_factor, :].copy()
    thorax_ds = thorax.iloc[::downsample_factor, :].copy()
    spo2_ds = spo2.iloc[::int(downsample_factor/8), :].copy()

    t0 = flow_ds['time'].iloc[0]
    flow_ds['time_sec'] = (flow_ds['time'] - t0).dt.total_seconds()
    thorax_ds['time_sec'] = (thorax_ds['time'] - t0).dt.total_seconds()
    spo2_ds['time_sec'] = (spo2_ds['time'] - t0).dt.total_seconds()
    events['start_sec'] = (events['start_time'] - t0).dt.total_seconds()
    events['end_sec'] = (events['end_time'] - t0).dt.total_seconds()

    plt.figure(figsize=(20,10))

    plt.subplot(3,1,1)
    plt.plot(flow_ds['time_sec'], flow_ds['flow'], label='Nasal Airflow', color='blue')
    for _, row in events.iterrows():
        plt.axvspan(row['start_sec'], row['end_sec'], color='red', alpha=0.3)
    plt.title("Nasal Airflow with Breathing Events")
    plt.ylabel("Flow")
    plt.legend()

    plt.subplot(3,1,2)
    plt.plot(thorax_ds['time_sec'], thorax_ds['thorac'], label='Thoracic Movement', color='orange')
    plt.title("Thoracic Movement")
    plt.ylabel("Movement")
    plt.legend()

    plt.subplot(3,1,3)
    plt.plot(spo2_ds['time_sec'], spo2_ds['spo2'], label='SpO2', color='green')
    plt.title("SpO2")
    plt.ylabel("Oxygen Saturation")
    plt.xlabel("Time (seconds since start)")
    plt.legend()

    plt.tight_layout()

    output_dir = "Visualizations"
    os.makedirs(output_dir, exist_ok=True)
    participant_name = os.path.basename(participant_dir)
    output_file = os.path.join(output_dir, participant_name + "_visualization.pdf")
    plt.savefig(output_file)
    plt.close()
    print(f"Visualization saved: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-name", type=str, help="Participant folder path")
    args = parser.parse_args()
    visualize_participant(args.name)