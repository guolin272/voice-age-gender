# Alle Vergleichslaeufe mit 3 Seeds (ca. 9 x 3-4 Minuten auf einer RTX 3060 Ti).
# Aufruf im Projektordner mit aktivierter .venv:   .\run_ablations.ps1
foreach ($seed in 1, 2, 3) {
    python -m src.train --run-name "pretrained_s$seed" --seed $seed
    python -m src.train --run-name "scratch_s$seed" --seed $seed --no-pretrained
    python -m src.train --run-name "age_only_s$seed" --seed $seed --gender-weight 0
}
python -m src.summarize_runs
