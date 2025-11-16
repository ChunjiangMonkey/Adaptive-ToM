import argparse
import os
import re
import numpy as np


def calculate_same(file_path, use_lines):
    same_count = 0
    different_count = 0

    with open(file_path, "r") as file:
        lines = file.readlines()
        for line in lines[:use_lines]:
            items = line.strip().split(",")
            # print(items)
            if items[0] == items[1]:
                same_count += 1
            else:
                different_count += 1
    return different_count / use_lines


def calculate_confidence(file_path):
    with open(file_path, "r") as file:
        line = file.readline()
        items = line.strip().split()
        assert len(items) == 3
        return [float(item) for item in items]


parser = argparse.ArgumentParser(description="agruement parser")
parser.add_argument("horizon", type=int, help="horizon")
parser.add_argument("exp_name", type=str, help="exp_name")
args = parser.parse_args()
horizon = args.horizon
# horizon = 5
exp_name = args.exp_name

main_folder = os.path.join("results", exp_name)

results = {}

for sub_folder in os.listdir(main_folder):
    sub_folder_path = os.path.join(main_folder, sub_folder)

    if os.path.isdir(sub_folder_path):
        scores = []
        confidences = []
        for exp_folder in os.listdir(sub_folder_path):
            # score
            score_file_path = os.path.join(sub_folder_path, exp_folder, "action.csv")
            if os.path.isfile(score_file_path):
                try:
                    scores.append(calculate_same(score_file_path, horizon))
                except ValueError:
                    print(f"Can not find {score_file_path}")
        if scores:
            mean_score = np.mean(scores)
            std_score = np.std(scores, ddof=1)
            results[sub_folder] = (mean_score, std_score, len(scores))


def extract_numbers(key):
    match = re.findall(r"(\d+)(?:st|nd|rd|th)", key)
    if match and len(match) >= 2:
        return int(match[0]), int(match[1])
    return (float("inf"), float("inf"))


sorted_keys = sorted(results.keys(), key=extract_numbers)

output_file = os.path.join(main_folder, "score.txt")
with open(output_file, "w") as f:
    f.write("Subfolder,Mean,Std,N\n")
    for key in sorted_keys:
        f.write(f"{key} {results[key][0]*75:.2f} ({results[key][1]*75:.2f}) {results[key][2]}\n")
        print(key)

print(f"Calculate finish! Save data in {output_file}")
