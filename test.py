import matplotlib.pyplot as plt
import time
import statistics
from pars import fetch_data_from_url, parse_vrp_data
from ACO import RankBasedACO


URL = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/vrpnc1.txt"
RUNS_PER_SCENARIO = 5
MAX_ITER = 50

scenarios = [
    {"name": "Baseline", "beta": 2.0, "alpha": 1.0, "n_ants": 20, "rho": 0.1},
    {"name": "Greedy (B=5)", "beta": 5.0, "alpha": 1.0, "n_ants": 20, "rho": 0.1},
    {"name": "Blind (B=0)", "beta": 0.0, "alpha": 1.0, "n_ants": 20, "rho": 0.1},
    {"name": "No pher (A=0)", "alpha": 0.0, "beta": 2.0, "n_ants": 20, "rho": 0.1},
    {"name": "Strong pher (A=5)",  "alpha": 5.0, "beta": 2.0, "n_ants": 20, "rho": 0.1},
    {"name": "Ants=5", "beta": 2.0, "alpha": 1.0, "n_ants": 5,  "rho": 0.1},
    {"name": "Ants=50", "beta": 2.0, "alpha": 1.0, "n_ants": 50, "rho": 0.1},
    {"name": "Fast Evap", "beta": 2.0, "alpha": 1.0, "n_ants": 20, "rho": 0.5},
]

def run_experiment():
    raw_text = fetch_data_from_url(URL)
    if not raw_text: return
    coords, demand, capacity = parse_vrp_data(raw_text)
    
    print(f"Clients: {len(coords)-1}. Runs: {RUNS_PER_SCENARIO}. Iterations: {MAX_ITER}")
    print("-" * 75)
    print(f"{'Scenario':<18} | {'Avg Dist':<10} | {'Min Dist':<10} | {'Avg Time (s)':<10}")
    print("-" * 75)

    results_for_plot = []

    for sc in scenarios:
        dists = []
        times = []
        
        for r in range(RUNS_PER_SCENARIO):
            start_time = time.time()
            
            aco = RankBasedACO(coords=coords, demand=demand, capacity=capacity,
                               n_ants=sc['n_ants'],
                               beta=sc['beta'],
                               alpha=sc['alpha'],
                               rho=sc['rho'],
                               w_rank=5)
            
            for _ in range(MAX_ITER):
                aco.run_epoch()
            
            duration = time.time() - start_time
            dists.append(aco.global_best_dist)
            times.append(duration)
            
        avg_dist = statistics.mean(dists)
        min_dist = min(dists)
        avg_time = statistics.mean(times)
        
        print(f"{sc['name']:<18} | {avg_dist:<10.2f} | {min_dist:<10.2f} | {avg_time:<10.4f}")
        
        results_for_plot.append({
            "name": sc['name'],
            "avg_dist": avg_dist
        })

    names = [res['name'] for res in results_for_plot]
    values = [res['avg_dist'] for res in results_for_plot]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, values, color='#4CAF50', edgecolor='black')
    
    plt.xlabel('Параметри (Сценарій)')
    plt.ylabel('Середня довжина (менше = краще)')
    plt.title(f'Вплив параметрів на результат (після {MAX_ITER} ітерацій)')
    
    if values:
        plt.ylim(min(values) * 0.9, max(values) * 1.1)
    
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, height, 
                 f'{height:.1f}', ha='center', va='bottom')
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run_experiment()
