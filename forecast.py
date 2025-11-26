import numpy as np

def forecast_with_uncertainty(data):
    mean_value = np.mean(data)
    std_value = np.std(data)
    lower_bound = mean_value - 2 * std_value
    upper_bound = mean_value + 2 * std_value

    return {
        "mean_forecast": mean_value,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound
    }
