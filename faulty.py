import numpy as np
import pandas as pd

def introduce_s9_fault(input_txt_path, output_txt_path, sensor_index=8):
    """
    Introduce bias drift and Gaussian noise faults in the s9 sensor (index 8, 0-based)
    of the FD001 CMAPSS dataset loaded from txt file and output modified txt file.

    Parameters:
    - input_txt_path: str, path to original FD001 txt file
    - output_txt_path: str, path to save faulty sensor txt file
    - sensor_index: int, zero-based index for s9 sensor in dataset columns
    """

    # Read the original dataset (space-separated)
    # Dataset format: columns = unit, cycle, 21 sensors + 3 operating conditions (assumed)
    df = pd.read_csv(input_txt_path, sep='\s+', header=None)

    # The s9 sensor is the 10th sensor after unit and cycle columns (0-based index 8 + 2 offset)
    s9_col = sensor_index + 2

    # Extract sensor values
    sensor_vals = df[s9_col].values.astype(float)

    # Generate a linearly increasing bias drift from 0 to 5% of sensor range
    bias_drift = np.linspace(0, 0.05 * np.ptp(sensor_vals), len(sensor_vals))

    # Generate Gaussian noise with 2% of sensor std dev
    noise_std = 0.02 * np.std(sensor_vals)
    noise = np.random.normal(0, noise_std, size=len(sensor_vals))

    # Apply drift and noise
    faulty_vals = sensor_vals + bias_drift + noise

    # Replace the s9 sensor column values with faulty data
    df[s9_col] = faulty_vals

    # Save to output file with space separation and no header/index
    df.to_csv(output_txt_path, sep=' ', header=False, index=False, float_format='%.6f')

    print(f"Faulty dataset with s9 sensor fault saved to {output_txt_path}")

# Example usage
input_file = "/Users/malharvedak/Reg_GAN/CMAPSSData/test_FD001.txt"  # Replace with your original dataset txt path
output_file = "FD001_faulty_s9_test.txt"

introduce_s9_fault(input_file, output_file)
