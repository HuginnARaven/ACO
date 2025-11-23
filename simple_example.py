from ACO import RankBasedACO

capacity = 10
demand = {0: 0, 1: 4, 2: 6, 3: 3}

# 0: {1: 7, 2: 9, 3: 3}
# 1: {0: 7, 2: 4, 3: 6}
# 2: {0: 9, 1: 4, 3: 2}
# 3: {0: 3, 1: 6, 2: 2}

dist_matrix = [
    [0, 7, 9, 3],
    [7, 0, 4, 6],
    [9, 4, 0, 2],
    [3, 6, 2, 0]
]

def main():
    print("Запуск на малому тестовому прикладі...")
    
    aco = RankBasedACO(demand=demand, 
                       capacity=capacity, 
                       dist_matrix=dist_matrix,
                       n_ants=5,
                       alpha=1.0, 
                       beta=2.0, 
                       rho=0.1)
    
    for i in range(10):
        best_tour, best_dist = aco.run_epoch()
        print(f"Iter {i+1}: Path {best_tour} | Cost {best_dist}")

    print("\n--- Фінальний результат ---")
    print(f"Маршрут: {best_tour}")
    print(f"Вартість: {best_dist}")

if __name__ == "__main__":
    main()
