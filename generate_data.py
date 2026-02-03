import argparse
import numpy as np
import os
import h5py


def load_h5_data(filename):
    """
    Load traffic data from HDF5 file using h5py.
    Returns data array and timestamps.
    """
    with h5py.File(filename, 'r') as f:
        # Print structure for debugging
        print(f"HDF5 file keys: {list(f.keys())}")
        
        # Handle different HDF5 structures
        if 'df' in f:
            # Pandas-style HDF5 (e.g., METR-LA from DCRNN)
            df_group = f['df']
            print(f"df group keys: {list(df_group.keys())}")
            
            # Get data values
            if 'block0_values' in df_group:
                data = df_group['block0_values'][:]
            elif 'values' in df_group:
                data = df_group['values'][:]
            else:
                # Try to find data in axis items
                for key in df_group.keys():
                    if 'block' in key and 'values' in key:
                        data = df_group[key][:]
                        break
            
            # Get timestamps - check both axes and pick the one matching data's time dimension
            # In pandas HDF5: axis0=index(rows), axis1=columns
            # But some files have them swapped
            timestamps = None
            if 'axis0' in df_group and 'axis1' in df_group:
                axis0 = df_group['axis0'][:]
                axis1 = df_group['axis1'][:]
                print(f"axis0 shape: {axis0.shape}, dtype: {axis0.dtype}")
                print(f"axis1 shape: {axis1.shape}, dtype: {axis1.dtype}")
                
                # Pick the axis that matches the number of time samples
                if len(axis0) == data.shape[0]:
                    timestamps = axis0
                elif len(axis1) == data.shape[0]:
                    timestamps = axis1
                else:
                    print(f"Warning: Neither axis matches data time dimension {data.shape[0]}")
            elif 'axis1' in df_group:
                timestamps = df_group['axis1'][:]
            elif 'axis0' in df_group:
                timestamps = df_group['axis0'][:]
            elif 'index' in df_group:
                timestamps = df_group['index'][:]
        else:
            # Non-pandas HDF5 structure (e.g., PEMS-BAY with 'speed' group)
            # Look for common dataset names or explore groups
            data = None
            timestamps = None
            
            for key in f.keys():
                item = f[key]
                print(f"Checking key '{key}': type = {type(item)}")
                
                if isinstance(item, h5py.Dataset):
                    # Direct dataset
                    if key in ['data', 'values', 'speed']:
                        data = item[:]
                    elif key in ['timestamps', 'time', 'index']:
                        timestamps = item[:]
                elif isinstance(item, h5py.Group):
                    # It's a group - look inside
                    print(f"  Group '{key}' keys: {list(item.keys())}")
                    
                    # Check for block0_values (pandas-style inside group)
                    if 'block0_values' in item:
                        data = item['block0_values'][:]
                        if 'axis0' in item and 'axis1' in item:
                            axis0 = item['axis0'][:]
                            axis1 = item['axis1'][:]
                            print(f"  axis0 shape: {axis0.shape}, axis1 shape: {axis1.shape}")
                            if len(axis0) == data.shape[0]:
                                timestamps = axis0
                            elif len(axis1) == data.shape[0]:
                                timestamps = axis1
                    else:
                        # Look for any dataset inside the group
                        for subkey in item.keys():
                            subitem = item[subkey]
                            if isinstance(subitem, h5py.Dataset):
                                arr = subitem[:]
                                print(f"  Found dataset '{subkey}': shape = {arr.shape}")
                                # Assume largest 2D array is the data
                                if arr.ndim >= 2 and (data is None or arr.size > data.size):
                                    data = arr
                                elif arr.ndim == 1 and timestamps is None:
                                    timestamps = arr
            
            if data is None:
                raise ValueError(f"Could not find data in HDF5 file. Keys: {list(f.keys())}")
    
    # Ensure data is (num_samples, num_nodes)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    
    print(f"Loaded data shape: {data.shape}")
    if timestamps is not None:
        print(f"Timestamps shape: {timestamps.shape}, dtype: {timestamps.dtype}")
    
    return data, timestamps


def generate_graph_seq2seq_io_data(
        data, timestamps, x_offsets, y_offsets, add_time_in_day=True, add_day_in_week=False, scaler=None
):
    """
    Generate samples from traffic data.
    :param data: numpy array of shape (num_samples, num_nodes)
    :param timestamps: numpy array of timestamps (or None)
    :param x_offsets:
    :param y_offsets:
    :param add_time_in_day:
    :param add_day_in_week:
    :param scaler:
    :return:
    # x: (epoch_size, input_length, num_nodes, input_dim)
    # y: (epoch_size, output_length, num_nodes, output_dim)
    """
    num_samples, num_nodes = data.shape
    data_expanded = np.expand_dims(data, axis=-1)
    data_list = [data_expanded]
    
    if add_time_in_day and timestamps is not None:
        # Convert timestamps to datetime64 if needed
        if timestamps.dtype.kind == 'i':  # integer timestamps (nanoseconds)
            dt_index = timestamps.astype('datetime64[ns]')
        elif timestamps.dtype.kind == 'S' or timestamps.dtype.kind == 'U':  # string
            dt_index = np.array([np.datetime64(ts) for ts in timestamps])
        else:
            dt_index = timestamps.astype('datetime64[ns]')
        
        # Compute time of day as fraction [0, 1)
        time_ind = (dt_index - dt_index.astype("datetime64[D]")) / np.timedelta64(1, "D")
        time_in_day = np.tile(time_ind.reshape(-1, 1, 1), [1, num_nodes, 1])
        data_list.append(time_in_day)
    elif add_time_in_day and timestamps is None:
        print("Warning: add_time_in_day=True but no timestamps available. Skipping.")
        
    if add_day_in_week and timestamps is not None:
        if timestamps.dtype.kind == 'i':
            dt_index = timestamps.astype('datetime64[ns]')
        else:
            dt_index = timestamps.astype('datetime64[ns]')
        # Get day of week (0=Monday, 6=Sunday)
        # numpy datetime64 doesn't have direct dayofweek, compute manually
        days_since_epoch = (dt_index - np.datetime64('1970-01-01', 'D')).astype(int)
        day_of_week = (days_since_epoch + 3) % 7  # 1970-01-01 was Thursday (3)
        day_in_week = np.zeros(shape=(num_samples, num_nodes, 7))
        for i in range(num_samples):
            day_in_week[i, :, day_of_week[i]] = 1
        data_list.append(day_in_week)
    elif add_day_in_week and timestamps is None:
        print("Warning: add_day_in_week=True but no timestamps available. Skipping.")

    data_concat = np.concatenate(data_list, axis=-1)
    # epoch_len = num_samples + min(x_offsets) - max(y_offsets)
    x, y = [], []
    # t is the index of the last observation.
    min_t = abs(min(x_offsets))
    max_t = abs(num_samples - abs(max(y_offsets)))  # Exclusive
    for t in range(min_t, max_t):
        x_t = data_concat[t + x_offsets, ...]
        y_t = data_concat[t + y_offsets, ...]
        x.append(x_t)
        y.append(y_t)
    x = np.stack(x, axis=0)
    y = np.stack(y, axis=0)
    return x, y


def generate_train_val_test(args):
    # Load data using h5py instead of pandas
    data, timestamps = load_h5_data(args.traffic_df_filename)
    # 0 is the latest observed sample.
    x_offsets = np.sort(
        # np.concatenate(([-week_size + 1, -day_size + 1], np.arange(-11, 1, 1)))
        np.concatenate((np.arange(-11, 1, 1),))
    )
    # Predict the next one hour
    y_offsets = np.sort(np.arange(1, 13, 1))
    # x: (num_samples, input_length, num_nodes, input_dim)
    # y: (num_samples, output_length, num_nodes, output_dim)
    x, y = generate_graph_seq2seq_io_data(
        data,
        timestamps,
        x_offsets=x_offsets,
        y_offsets=y_offsets,
        add_time_in_day=True,
        add_day_in_week=False,
    )

    print("x shape: ", x.shape, ", y shape: ", y.shape)
    # Write the data into npz file.
    # num_test = 6831, using the last 6831 examples as testing.
    # for the rest: 7/8 is used for training, and 1/8 is used for validation.
    num_samples = x.shape[0]
    num_test = round(num_samples * 0.2)
    num_train = round(num_samples * 0.7)
    num_val = num_samples - num_test - num_train

    # train
    x_train, y_train = x[:num_train], y[:num_train]
    # val
    x_val, y_val = (
        x[num_train: num_train + num_val],
        y[num_train: num_train + num_val],
    )
    # test
    x_test, y_test = x[-num_test:], y[-num_test:]

    for cat in ["train", "val", "test"]:
        _x, _y = locals()["x_" + cat], locals()["y_" + cat]
        print(cat, "x: ", _x.shape, "y:", _y.shape)
        np.savez_compressed(
            os.path.join(args.output_dir, "%s.npz" % cat),
            x=_x,
            y=_y,
            x_offsets=x_offsets.reshape(list(x_offsets.shape) + [1]),
            y_offsets=y_offsets.reshape(list(y_offsets.shape) + [1]),
        )


def main(args):
    print("Generating training data")
    generate_train_val_test(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir", type=str, default="data/", help="Output directory."
    )
    parser.add_argument(
        "--traffic_df_filename",
        type=str,
        default="data/metr-la.h5",
        help="Raw traffic readings.",
    )
    args = parser.parse_args()
    main(args)