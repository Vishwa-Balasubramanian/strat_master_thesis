import numpy as np
import yaml


def load_tsf_file(path):
    metadata = {}
    raw_series = []
    data_started = False

    with open(path, encoding="latin-1", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith("@"):
                lower_line = line.lower()

                if lower_line.startswith("@data"):
                    data_started = True
                    continue

                parts = line.split(" ", 1)
                if len(parts) == 2:
                    key = parts[0].replace("@", "").strip()
                    value = parts[1].strip()
                    metadata[key] = value

                continue

            if data_started:
                parts = line.split(":")

                # TSF files usually store the series values in the last column
                values_str = parts[-1]

                values = []
                has_missing = False

                for value in values_str.split(","):
                    value = value.strip()

                    if value in ["?", "NaN", "nan", ""]:
                        has_missing = True
                        break

                    try:
                        values.append(float(value))
                    except ValueError:
                        has_missing = True
                        break

                if has_missing:
                    continue

                if len(values) > 0:
                    raw_series.append(np.asarray(values, dtype=np.float32))

    return raw_series, metadata


def build_windows(
    raw_series,
    horizon,
    context_length,
    normalize=True,
    use_mask=False,
):
    input_windows = []
    target_windows = []
    means = []
    stds = []

    skipped_missing = 0
    skipped_short = 0

    variable_length = str(context_length).lower() == "max" or use_mask

    for series in raw_series:
        series = np.asarray(series, dtype=np.float32)

        if np.isnan(series).any():
            skipped_missing += 1
            continue

        if variable_length:
            if len(series) <= horizon:
                skipped_short += 1
                continue

            input_window = series[:-horizon]
            target_window = series[-horizon:]

            if len(input_window) == 0:
                skipped_short += 1
                continue

        else:
            context_length = int(context_length)

            if len(series) < context_length + horizon:
                skipped_short += 1
                continue

            input_window = series[-(context_length + horizon) : -horizon]
            target_window = series[-horizon:]

        if normalize:
            mean = input_window.mean()
            std = input_window.std()

            if std < 1e-8:
                std = 1.0

            input_window = (input_window - mean) / std
            target_window = (target_window - mean) / std
        else:
            mean = 0.0
            std = 1.0

        input_windows.append(input_window.astype(np.float32))
        target_windows.append(target_window.astype(np.float32))
        means.append(mean)
        stds.append(std)

    if len(input_windows) == 0:
        raise ValueError("No usable series found after window creation.")

    if variable_length:
        max_context_length = max(len(x) for x in input_windows)

        X = []

        for input_window in input_windows:
            length = len(input_window)
            pad_length = max_context_length - length

            padded_values = np.zeros(max_context_length, dtype=np.float32)
            mask = np.zeros(max_context_length, dtype=np.float32)

            # Left padding: latest real values stay near the forecast point
            padded_values[pad_length:] = input_window
            mask[pad_length:] = 1.0

            # Channel 0 = value, channel 1 = mask
            two_channel_input = np.stack([padded_values, mask], axis=-1)
            X.append(two_channel_input)

        X = np.asarray(X, dtype=np.float32)

    else:
        X = np.asarray(input_windows, dtype=np.float32)
        X = X[..., None]

    y = np.asarray(target_windows, dtype=np.float32)

    stats = {
        "mean": np.asarray(means, dtype=np.float32)[:, None],
        "std": np.asarray(stds, dtype=np.float32)[:, None],
    }

    return X, y, stats, skipped_missing, skipped_short


def load_dataset_from_config(
    dataset_name,
    config_path="configs/datasets.yaml",
    normalize=True,
):
    with open(config_path, encoding="utf-8") as f:
        configs = yaml.safe_load(f)

    if dataset_name not in configs:
        raise ValueError(
            f"Dataset '{dataset_name}' not found in config file: {config_path}"
        )

    dataset_config = configs[dataset_name]

    path = dataset_config["path"]
    horizon = int(dataset_config["horizon"])
    context_length = dataset_config["context_length"]
    use_mask = bool(dataset_config.get("use_mask", False))

    raw_series, metadata = load_tsf_file(path)

    if len(raw_series) == 0:
        raise ValueError(f"No raw series loaded from file: {path}")

    raw_lengths = [len(s) for s in raw_series]

    print("=" * 80)
    print("Dataset:", dataset_name)
    print("Path:", path)
    print(
        "Frequency:", dataset_config.get("frequency", metadata.get("frequency", None))
    )
    print("Horizon:", horizon)
    print("Context length:", context_length)
    print("Use mask:", use_mask)
    print("Raw series:", len(raw_series))
    print("Min length:", min(raw_lengths))
    print("Max length:", max(raw_lengths))

    X, y, stats, skipped_missing, skipped_short = build_windows(
        raw_series=raw_series,
        horizon=horizon,
        context_length=context_length,
        normalize=normalize,
        use_mask=use_mask,
    )

    print("Usable series:", len(X))
    print("Skipped missing:", skipped_missing)
    print("Skipped short:", skipped_short)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Normalized:", normalize)
    print("=" * 80)

    return X, y, stats, metadata, dataset_config


def inverse_normalize(y, stats):
    mean = stats["mean"]
    std = stats["std"]
    return y * std + mean
