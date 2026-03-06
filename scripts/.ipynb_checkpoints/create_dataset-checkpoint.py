import os
import pandas as pd
import numpy as np

WINDOW_SIZE = 30
OVERLAP = 0.5
FLOW_FS = 32
THORAX_FS = 32
SPO2_FS = 4

def parse_datetime_flexible(x):
    x = str(x).strip()
    try:
        # full datetime
        return pd.to_datetime(x.replace(',', '.'), format="%d.%m.%Y %H:%M:%S.%f", dayfirst=True)
    except:
        parts = x.split(':')
        if len(parts) == 3:
            h, m, s = parts
        elif len(parts) == 2:
            h = 0
            m, s = parts
        else:
            raise ValueError(f"Unrecognized time format: {x}")
        s_float = float(s.replace(',', '.'))
        return pd.Timestamp(0) + pd.Timedelta(hours=int(h), minutes=int(m), seconds=s_float)

def read_signal(file_path, col_name):
    df = pd.read_csv(file_path, sep=';', names=['time', col_name], engine='python', dtype=str)
    df['time'] = df['time'].apply(parse_datetime_flexible)
    df[col_name] = df[col_name].str.replace(',', '.').astype(float)
    return df

def read_events(file_path):
    df = pd.read_csv(file_path, sep=';', names=['time_range','duration','event','stage'], engine='python', dtype=str)
    df[['start_time','end_time']] = df['time_range'].str.split('-', expand=True)
    df['start_time'] = df['start_time'].apply(parse_datetime_flexible)
    df['end_time'] = df['end_time'].apply(parse_datetime_flexible)
    return df

def create_windows(signal_df, window_size_sec, fs):
    step = int(window_size_sec * fs * (1 - OVERLAP))
    win_len = int(window_size_sec * fs)
    data = signal_df.iloc[:,1].values
    windows = []
    for start in range(0, len(data)-win_len+1, step):
        windows.append(data[start:start+win_len])
    return windows

def assign_labels(windows, signal_times, events_df, window_size_sec, fs):
    labels = []
    step = int(window_size_sec * fs * (1 - OVERLAP))
    win_len = int(window_size_sec * fs)
    times = signal_times.values
    for start_idx in range(0, len(times)-win_len+1, step):
        end_idx = start_idx + win_len
        start_time = times[start_idx]
        end_time = times[end_idx-1]
        label = 'Normal'
        for _, evt in events_df.iterrows():
            latest_start = max(start_time, evt['start_time'])
            earliest_end = min(end_time, evt['end_time'])
            overlap = (earliest_end - latest_start).total_seconds()
            if overlap > window_size_sec / 2:
                label = evt['event']
                break
        labels.append(label)
    return labels

def process_participant(participant_dir):
    participant_name = os.path.basename(participant_dir)
    flow = read_signal(os.path.join(participant_dir, "flow.txt"), 'flow')
    thorax = read_signal(os.path.join(participant_dir, "Thorac.txt"), 'thorax')
    spo2 = read_signal(os.path.join(participant_dir, "SPO2.txt"), 'spo2')
    events = read_events(os.path.join(participant_dir, "Flow Events.txt"))

    flow_windows = create_windows(flow, WINDOW_SIZE, FLOW_FS)
    thorax_windows = create_windows(thorax, WINDOW_SIZE, THORAX_FS)
    spo2_windows = create_windows(spo2, WINDOW_SIZE, SPO2_FS)
    flow_labels = assign_labels(flow_windows, flow['time'], events, WINDOW_SIZE, FLOW_FS)

    n_windows = len(flow_windows)
    df = pd.DataFrame({
        'participant': [participant_name]*n_windows,
        'flow_window': flow_windows,
        'thorax_window': thorax_windows[:n_windows],
        'spo2_window': spo2_windows[:n_windows],
        'label': flow_labels
    })
    return df

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-in_dir", required=True)
    parser.add_argument("-out_dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    participants = [d for d in os.listdir(args.in_dir)
                    if os.path.isdir(os.path.join(args.in_dir, d)) and not d.startswith('.')]
    all_data = []

    for p in participants:
        print(f"Processing {p}...")
        try:
            df = process_participant(os.path.join(args.in_dir, p))
            all_data.append(df)
        except Exception as e:
            print(f"Skipping {p} due to error: {e}")

    if all_data:
        final_df = pd.concat(all_data, ignore_index=True)
        final_df.to_csv(os.path.join(args.out_dir, "breathing_dataset.csv"), index=False)
        print(f"Dataset saved: {os.path.join(args.out_dir, 'breathing_dataset.csv')}")
    else:
        print("No data processed. Check input files.")

if __name__ == "__main__":
    main()