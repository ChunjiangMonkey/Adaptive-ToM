#!/bin/zsh

parallel_jobs=10
horizon=15
exp_num=5
exp_nickname="run"
model_name="llama"
memory_settings=("memory_one" "memory_N")
adaptive_algs=("FTL" "Hedge")

player1_types=("adaptive" "0th_tom" "1st_tom" "2nd_tom")
player2_types=("adaptive" "0th_tom" "1st_tom" "2nd_tom")

for memory_setting in "${memory_settings[@]}"; do
    for adaptive_alg in "${adaptive_algs[@]}"; do
        timestamp=$(date +"%Y-%m-%d_%H-%M-%S")
        for player1_type in "${player1_types[@]}"; do
            for player2_type in "${player2_types[@]}"; do
            if [[ "$player1_type" == "adaptive" || "$player2_type" == "adaptive" ]]; then
                for pid in {1..$exp_num}; do
                    exp_name="${timestamp}_${memory_setting}_${adaptive_alg}_${exp_nickname}"
                    echo "python main.py --player1_type=$player1_type --player2_type=$player2_type --model_name=$model_name --pid=$pid --exp_name=$exp_name --horizon=$horizon --memory_setting=$memory_setting --use_non_coordiantion_opening --adaptive_alg=$adaptive_alg"
                done
            fi
            done
        done
    done
done | parallel -j "${parallel_jobs}" --ungroup