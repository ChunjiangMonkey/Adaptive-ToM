#!/bin/zsh

parallel_jobs=32
horizon=400
exp_num=10
cook_time=20

exp_nickname="run"
model_name="llama"
adaptive_algs=("FTL" "Hedge")
player1_types=("adaptive" "0th_tom" "1st_tom" "2nd_tom")
player2_types=("adaptive" "0th_tom" "1st_tom" "2nd_tom")

for adaptive_alg in "${adaptive_algs[@]}"; do
    timestamp=$(date +"%Y-%m-%d_%H-%M-%S")
    for player1_type in "${player1_types[@]}"; do
        for player2_type in "${player2_types[@]}"; do
            if [[ "$player1_type" == "adaptive" || "$player2_type" == "adaptive" ]]; then
                for pid in $(seq 1 $exp_num); do
                    exp_name="${timestamp}_${adaptive_alg}_${exp_nickname}"
                    echo "python main.py --player1_type=$player1_type --player2_type=$player2_type --model_name=$model_name --pid=$pid --exp_name=$exp_name --horizon=$horizon --adaptive_alg=$adaptive_alg --cook_time=$cook_time --use_counter"
                done
            fi
        done
    done
done | parallel -j "${parallel_jobs}" --ungroup
