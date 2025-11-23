# main.py
import matplotlib.pyplot as plt
from pars import parse_vrp_data, fetch_data_from_url
from ACO import RankBasedACO
import time

URL = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/vrpnc1.txt" # 50 клієнтів
# URL = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/vrpnc2.txt" # 75 клієнтів
# URL = "https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/vrpnc3.txt" # 100 клієнтів

def plot_update(coords, best_tour, dist, iteration):
    plt.clf()
    x = [c[0] for c in coords]
    y = [c[1] for c in coords]
    
    plt.scatter(x[1:], y[1:], c='blue', s=30, label='Clients')
    plt.scatter(x[0], y[0], c='red', s=100, marker='s', label='Depot')
    
    if best_tour:
        colors = ['g', 'c', 'm', 'y', 'k', 'orange', 'purple']
        current_seg = [0]
        route_idx = 0
        
        for node in best_tour[1:]:
            current_seg.append(node)
            if node == 0:
                seg_x = [coords[n][0] for n in current_seg]
                seg_y = [coords[n][1] for n in current_seg]
                plt.plot(seg_x, seg_y, c=colors[route_idx % len(colors)], alpha=0.7, linewidth=1.5)
                current_seg = [0]
                route_idx += 1
            
    plt.title(f"Rank-Based ACO | Ітерація: {iteration} | Дистанцція: {dist:.2f}")
    plt.legend()
    plt.draw()
    plt.pause(0.01)

def main():
    raw_text = fetch_data_from_url(URL)
    
    if not raw_text:
        print("Не вдалося отримати дані. Перевір URL або інтернет.")
        return

    coords, demand, capacity = parse_vrp_data(raw_text)
    print(f"Клієнтів: {len(coords)-1}, Місткість авто: {capacity}")
    
    aco = RankBasedACO(coords=coords, demand=demand, capacity=capacity, n_ants=20, w_rank=5, alpha=1.0, beta=2.0, rho=0.1)
    
    MAX_ITER = 50
    
    plt.ion()
    plt.figure(figsize=(10, 8))
    
    history = []
    print("Початок оптимізації...")
    
    for i in range(MAX_ITER):
        best_tour, best_dist = aco.run_epoch()
        history.append(best_dist)
        print(f"Ітерація {i+1}: {best_dist:.2f}")
        plot_update(coords, best_tour, best_dist, i+1)
        
    plt.ioff()
    plt.show()

if __name__ == "__main__":
    main()
