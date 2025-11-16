import argparse
import os
import re
import numpy as np

parser = argparse.ArgumentParser(description="agruement parser")
parser.add_argument("exp_name", type=str, help="exp_name")
args = parser.parse_args()

exp_name = args.exp_name
main_folder = os.path.join("results", exp_name)

score_results = {}
success_results = {}
for sub_folder in os.listdir(main_folder):
    sub_folder_path = os.path.join(main_folder, sub_folder)

    if os.path.isdir(sub_folder_path):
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
                        if success == "True":
                            successes.append(1)
                        else:
                            successes.append(0)
                except ValueError:
                    print(f"Can not find {success_file_path}")
        scores = np.array(scores)
        successes = np.array(successes)

        mean_score = np.mean(scores)
        std_score = np.std(scores, ddof=1)
        score_results[sub_folder] = (mean_score, std_score, len(scores))

        mean_successful_rate = np.mean(successes)
        std_successful_rate = np.std(successes, ddof=1)
        success_results[sub_folder] = (
            mean_successful_rate,
            std_successful_rate,
            len(successes),
        )


def extract_numbers(key):
    match = re.findall(r"(\d+)(?:st|nd|rd|th)", key)
    if match and len(match) >= 2:
        return int(match[0]), int(match[1])
    return (float("inf"), float("inf"))


sorted_keys = sorted(score_results.keys(), key=extract_numbers)

output_file = os.path.join(main_folder, "successful_rate.txt")
with open(output_file, "w") as f:
    f.write("Subfolder,Mean,Std,number\n")
    for key in sorted_keys:
        f.write(f"{key} {success_results[key][0]*100:.2f}% {success_results[key][1]*100:.2f}% {success_results[key][2]:.2f}\n")

output_file = os.path.join(main_folder, "score.txt")
with open(output_file, "w") as f:
    f.write("Subfolder,Mean,Std,number\n")
    for key in sorted_keys:
        f.write(f"{key} {score_results[key][0]:.2f} {score_results[key][1]:.2f} {score_results[key][2]:.2f}\n")

print(f"Calculate finish! Save data in {output_file}")
