import argparse
import os
import re
import numpy as np

"""
Utility for aggregating grid-world experiment metrics into CSV reports.
"""


def parse_args():
    """
    Parse command line arguments for selecting an experiment folder.

    Returns:
        Parsed argparse.Namespace instance.
    """
    parser = argparse.ArgumentParser(description="Aggregate grid-world experiment statistics.")
    parser.add_argument("exp_name", type=str, help="Experiment folder name residing under results.")
    return parser.parse_args()


def extract_numbers(key):
    """
    Extract numeric tags from a result folder name for sorting purposes.

    Args:
        key: Folder name with embedded ordinal suffixes.

    Returns:
        Tuple of integers representing sort keys.
    """
    match = re.findall(r"(\d+)(?:st|nd|rd|th)", key)
    if match and len(match) >= 2:
        return int(match[0]), int(match[1])
    return (float("inf"), float("inf"))


def load_experiment_statistics(main_folder):
    """
    Traverse experiment folders and aggregate score and success statistics.

    Args:
        main_folder: Path containing per-configuration folders.

    Returns:
        Tuple of dictionaries mapping folder names to summary statistics.
    """
    score_results = {}
    success_results = {}
    for sub_folder in os.listdir(main_folder):
        sub_folder_path = os.path.join(main_folder, sub_folder)
        if not os.path.isdir(sub_folder_path):
            continue
        scores = []
        successes = []
        for exp_folder in os.listdir(sub_folder_path):
            score_file_path = os.path.join(sub_folder_path, exp_folder, "score.txt")
            success_file_path = os.path.join(sub_folder_path, exp_folder, "game_end.txt")
            if os.path.isfile(score_file_path):
                try:
                    with open(score_file_path, "r") as f:
                        score = float(f.read().strip())
                        scores.append(score)
                except ValueError:
                    print(f"Can not find {score_file_path}")
            if os.path.isfile(success_file_path):
                try:
                    with open(success_file_path, "r") as f:
                        success = f.read().strip()
                        successes.append(1 if success == "True" else 0)
                except ValueError:
                    print(f"Can not find {success_file_path}")
        scores = np.array(scores)
        successes = np.array(successes)
        mean_score = np.mean(scores)
        std_score = np.std(scores, ddof=1)
        score_results[sub_folder] = (mean_score, std_score, len(scores))
        mean_successful_rate = np.mean(successes)
        std_successful_rate = np.std(successes, ddof=1)
        success_results[sub_folder] = (mean_successful_rate, std_successful_rate, len(successes))
    return score_results, success_results


def write_summary(output_file, stats):
    """
    Dump statistics map to CSV format.

    Args:
        output_file: Destination path for the CSV.
        stats: Dictionary mapping folder names to statistic tuples.
    """
    with open(output_file, "w") as f:
        f.write("Subfolder,Mean,Std,number\n")
        for key in stats:
            f.write(f"{key},{stats[key][0]:.2f},{stats[key][1]:.2f},{stats[key][2]:.2f}\n")


def main():
    """
    Aggregate success rates and scores for a given experiment folder.
    """
    args = parse_args()
    main_folder = os.path.join("results", args.exp_name)
    score_results, success_results = load_experiment_statistics(main_folder)
    sorted_keys = sorted(score_results.keys(), key=extract_numbers)
    sorted_score_results = {key: score_results[key] for key in sorted_keys}
    sorted_success_results = {key: success_results[key] for key in sorted_keys}
    success_file = os.path.join(main_folder, "successful_rate.csv")
    write_summary(success_file, sorted_success_results)
    score_file = os.path.join(main_folder, "score.csv")
    write_summary(score_file, sorted_score_results)
    print(f"Calculate finish! Save data in {score_file}")


if __name__ == "__main__":
    main()
